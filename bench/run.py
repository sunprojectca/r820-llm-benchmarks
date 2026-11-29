#!/usr/bin/env python3
"""Standard-library, single-server llama.cpp HTTP benchmark. No pip dependencies."""
import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import statistics
import sys
import time
from urllib import request, error

PROMPT = (
    "Explain NUMA memory locality on a four-socket x86 server, including the "
    "tradeoffs of process affinity, page placement, thread migration, memory "
    "bandwidth, and how to benchmark CPU-only mixture-of-experts inference. "
    "Include concrete diagnostic examples and describe how you would validate "
    "a throughput improvement in a reproducible experiment."
)

def get_json(url, timeout=10):
    with request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())

def post_json(url, data, timeout):
    body = json.dumps(data).encode()
    req = request.Request(url, body, {"Content-Type": "application/json"}, method="POST")
    try:
        with request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            return json.loads(raw)
    except error.HTTPError as e:
        detail = e.read(8192).decode(errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e

def pick(d, *keys):
    for key in keys:
        value = d.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None

def summarize(response, seconds):
    t = response.get("timings") or {}
    if not isinstance(t, dict):
        t = {}
    predicted = pick(response, "tokens_predicted")
    evaluated = pick(response, "tokens_evaluated")
    gen_tps = pick(t, "predicted_per_second")
    prefill_tps = pick(t, "prompt_per_second")
    if gen_tps is None:
        n = pick(t, "predicted_n")
        ms = pick(t, "predicted_ms")
        if n is not None and ms and ms > 0: gen_tps = n * 1000 / ms
    if prefill_tps is None:
        n = pick(t, "prompt_n")
        ms = pick(t, "prompt_ms")
        if n is not None and ms and ms > 0: prefill_tps = n * 1000 / ms
    if predicted is None: predicted = pick(t, "predicted_n")
    if evaluated is None: evaluated = pick(t, "prompt_n")
    return {
        "wall_s": round(seconds, 4),
        "generated_tokens": predicted,
        "prompt_tokens": evaluated,
        "generation_tps": round(gen_tps, 5) if gen_tps is not None else None,
        "prompt_tps": round(prefill_tps, 5) if prefill_tps is not None else None,
        "truncated": response.get("truncated"),
        "stop_type": response.get("stop_type"),
        "has_timings": bool(t),
    }

def median(vals):
    return round(statistics.median(vals), 5) if vals else None

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:18089", help="Already-running server URL")
    ap.add_argument("--model", choices=["flash", "coder", "custom"], default="flash", help="Run label only; not a model switch")
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--predict", type=int, default=256)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--prompt-file", type=Path)
    ap.add_argument("--out", type=Path, default=Path.home()/"r820-bench-results")
    args = ap.parse_args()
    if args.runs < 1 or args.warmups < 0 or args.predict < 1:
        ap.error("runs >=1, warmups >=0, predict >=1 required")
    base = args.url.rstrip("/")
    try:
        health = get_json(base + "/health")
        props = get_json(base + "/props")
    except Exception as ex:
        print(f"Server unavailable or JSON unsupported: {ex}", file=sys.stderr)
        return 2
    if isinstance(health, dict) and health.get("status") not in (None, "ok"):
        print(f"Server not ready: {health}", file=sys.stderr); return 2
    model_path = props.get("model_path") or props.get("model_alias")
    if model_path:
        marker = "Qwen3.8-Flash-Next" if args.model == "flash" else "Qwen3-Coder-30B" if args.model == "coder" else None
        if marker and marker.lower() not in model_path.lower():
            print(f"ERROR: requested label {args.model!r} but running model is {model_path}", file=sys.stderr)
            return 3
    prompt = args.prompt_file.read_text() if args.prompt_file else PROMPT
    payload = {"prompt": prompt, "n_predict": args.predict, "temperature": 0,
               "seed": 42, "cache_prompt": False, "stream": False}
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.out / f"{stamp}_{args.model}_{args.label}"
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"timestamp_utc": stamp, "model_label": args.model, "label": args.label,
                "server_url": base, "server_model_path": model_path,
                "context": props.get("n_ctx"), "slots": props.get("total_slots"),
                "payload": payload, "runs": args.runs, "warmups": args.warmups,
                "note": "Server-reported timing preferred. Benchmark client does not change server/NUMA settings."}
    (run_dir/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    rows = []
    for idx in range(args.warmups + args.runs):
        is_warmup = idx < args.warmups
        label = f"warmup-{idx+1}" if is_warmup else f"run-{idx-args.warmups+1}"
        print(f"{label}: sending fixed prompt", flush=True)
        t0 = time.monotonic()
        try:
            reply = post_json(base + "/completion", payload, args.timeout)
        except Exception as ex:
            (run_dir/"ERROR.txt").write_text(f"{label}: {ex}\n")
            print(f"ERROR: {ex}; evidence saved to {run_dir}", file=sys.stderr)
            return 4
        elapsed = time.monotonic() - t0
        (run_dir/f"{label}.json").write_text(json.dumps(reply, indent=2, ensure_ascii=False)+"\n")
        row = {"run": label, "warmup": is_warmup, **summarize(reply, elapsed)}
        rows.append(row)
        print(f"  gen={row['generation_tps']} t/s prompt={row['prompt_tps']} t/s "
              f"tokens={row['generated_tokens']} wall={row['wall_s']}s", flush=True)
    with (run_dir/"runs.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    measured = [r for r in rows if not r["warmup"]]
    summary = {"generation_tps_median": median([r["generation_tps"] for r in measured if r["generation_tps"] is not None]),
               "prompt_tps_median": median([r["prompt_tps"] for r in measured if r["prompt_tps"] is not None]),
               "wall_s_median": median([r["wall_s"] for r in measured]),
               "generated_token_counts": [r["generated_tokens"] for r in measured],
               "valid_generation_timing_runs": sum(r["generation_tps"] is not None for r in measured),
               "runs": args.runs, "model_path": model_path,
               "warning": "Missing timings => t/s null; do not infer speed from wall time alone."}
    (run_dir/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2)); print(f"Evidence: {run_dir}")
    if summary["valid_generation_timing_runs"] != args.runs:
        print("WARN: timing incomplete; inspect server logs", file=sys.stderr)
        return 5
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
