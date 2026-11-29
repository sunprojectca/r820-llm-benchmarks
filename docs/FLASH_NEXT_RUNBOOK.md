# R820 CPU inference runbook — ik_llama.cpp + Qwen3.8-Flash-Next Q8_0

**Target:** Dell PowerEdge R820, Ubuntu 24.04, CPU-only, four NUMA nodes.  
**Model:** six-part `Qwen3.8-Flash-Next` Q8_0 GGUF; pass the *first* shard to llama-server.  
**Known local working source/build:** `/home/user/ik_llama-r820`, `build-cpu/bin/llama-server`.  
**Working configuration:** `GGML_NUMA_PLACE=1 GGML_NUMA_BLOCKED=1`, 32 generation threads, 32 batch threads, 32,768 context, `--numa distribute`, `--no-mmap`, `--jinja`, `-ngl 0`, port 18089.  
**Recorded comparable baseline (Nov 24):** median generation **12.450 tokens/sec** (three runs: 12.574, 12.450, 12.224), prompt processing ~22.065 tokens/sec. Later ~14–14.5 tokens/sec figures were discussed, but their complete run conditions have not been re-established here; do **not** relabel the 12.450 baseline as 14+.

> **Important fork distinction:** The previous working binary was built in `~/ik_llama-r820`, an `ik_llama.cpp`-derived codebase. The exact **Git remote, checkout branch, and commit** of that successful binary are *not yet verified*. Preserve and inspect that checkout before recloning or updating. The public upstream is [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), but upstream HEAD is not guaranteed to reproduce the existing binary or benchmark. No automatic `git pull` is included.

## 1. Inventory the current source and capture exact branch/commit

Run on the **R820 itself** (not the Windows/WSL client):

```bash
set -e
cd /home/user/ik_llama-r820
printf '\n--- REPO ---\n'
git remote -v
git branch --show-current
git status --short
git log -1 --format='%H %ci %s'
printf '\n--- BINARY ---\n'
ls -lh build-cpu/bin/llama-server
./build-cpu/bin/llama-server --version || true
printf '\n--- BUILD CACHE ---\n'
grep -E '^(CMAKE_BUILD_TYPE|GGML_NATIVE|GGML_BLAS|GGML_BLAS_VENDOR|GGML_OPENMP|GGML_CUDA):' build-cpu/CMakeCache.txt || true
printf '\n--- CPU / NUMA ---\n'
lscpu | grep -E 'Model name|Socket\(s\)|NUMA node\(s\)|CPU\(s\)|Thread\(s\) per core|Flags:' | cut -c1-180
numactl --hardware
```

Save the output with the benchmark results. **If your git remote points to a custom fork or branch, use that source to rebuild.** Replacing it with upstream may eliminate the modifications behind the NUMA gains.

## 2. Fresh clone (only if the working repo is absent)

The public starting point is the `ik_llama.cpp` project, **not** the unrelated `ggml-org/llama.cpp` checkout. A fresh checkout is a *new experimental build*, not the known-good reproduction.

```bash
sudo apt-get update
sudo apt-get install -y git cmake build-essential pkg-config \
  libcurl4-openssl-dev libgomp1 libopenblas-dev numactl curl jq

# Only if /home/user/ik_llama-r820 does not already exist:
git clone https://github.com/ikawrakow/ik_llama.cpp.git ~/ik_llama-r820
cd ~/ik_llama-r820
git remote -v
git branch --show-current
git log -1 --format='%H %ci %s'
```

If you know the old commit SHA, run `git checkout <exact-SHA>` *before building*. Without the SHA, the binary comparison is a new experiment.

## 3. Compile CPU-only optimized binaries

The following is a reproducible **candidate** build configuration for the R820's older Xeon CPUs. Do not force AVX-512, F16C, or other unsupported instructions. Keep the existing `build-cpu/` until you have archived its provenance; to avoid overwriting the golden build, compile to `build-cpu-repro/` first.

```bash
cd ~/ik_llama-r820
cmake -S . -B build-cpu-repro \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON \
  -DGGML_CUDA=OFF \
  -DGGML_BLAS=ON \
  -DGGML_BLAS_VENDOR=OpenBLAS

cmake --build build-cpu-repro --config Release -j "$(nproc)"
ls -lh build-cpu-repro/bin/llama-server
./build-cpu-repro/bin/llama-server --version
```

`GGML_BLAS=ON` can improve *prompt processing*; it is not a guarantee of faster token generation. If OpenBLAS configuration fails, do not silently change the current golden build. Diagnose the error or build another test directory with `-DGGML_BLAS=OFF` and compare. `GGML_NATIVE=ON` builds for the R820 CPU; do not copy that binary to unrelated hardware without checking instruction compatibility.

References: [ik_llama.cpp build guide](https://github.com/ikawrakow/ik_llama.cpp/blob/main/docs/build.md), [runtime parameters](https://github.com/ikawrakow/ik_llama.cpp/blob/main/docs/parameters.md).

## 4. Check the GGUF shards and hardware before launch

```bash
MODEL="$HOME/models/Qwen3.8-Flash-Next-GGUF/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf"
BIN="$HOME/ik_llama-r820/build-cpu/bin/llama-server"   # known working binary
# For the new build, change BIN to build-cpu-repro/bin/llama-server.

test -x "$BIN" || { echo "Missing server binary: $BIN"; exit 1; }
test -f "$MODEL" || { echo "Missing first model shard: $MODEL"; exit 1; }
ls -lh "$(dirname "$MODEL")"/*.gguf
free -h
numactl --hardware
```

All six shards must be present. This Q8 model can require well over 170 GiB of RAM at runtime; measure its actual RSS rather than relying on nominal GGUF file size. Use local-only listening unless remote network access is explicitly required.

## 5. Preflight: stop existing llama-server processes

**Your benchmark console previously refused to start when multiple `llama-server` instances were listening.** Stop the existing instances before starting a new model to avoid competing for RAM, CPU, and sockets. This interrupts active inference sessions.

```bash
pgrep -a -x llama-server || true
PIDS="$(pgrep -x llama-server || true)"
if [ -n "$PIDS" ]; then
  echo "Stopping llama-server PIDs: $PIDS"
  sudo kill -TERM $PIDS
  sleep 3
fi
if pgrep -x llama-server >/dev/null; then
  echo "ERROR: llama-server still running; inspect before continuing"
  pgrep -a -x llama-server
  exit 1
fi
ss -ltnp | grep ':18089 ' || true
```

If a service manager automatically restarts a server, identify and stop that specific unit (`systemctl status <unit>`) rather than racing its restart. **Do not** benchmark two simultaneous servers.

## 6. Set performance conditions and start the known baseline

On the earlier successful run, Linux automatic NUMA balancing was disabled and the CPUs were in performance mode. Both settings change host behavior; record the original values first and treat tuning changes as an explicit experiment.

```bash
cat /proc/sys/kernel/numa_balancing
for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  [ -f "$f" ] && cat "$f"
done | sort | uniq -c

# Optional: reproduce prior NUMA condition (requires sudo):
sudo sysctl -w kernel.numa_balancing=0
# Do not change governors automatically on a shared host.
```

Run the **existing known-good binary** in foreground first, with logs captured:

```bash
MODEL="$HOME/models/Qwen3.8-Flash-Next-GGUF/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf"
BIN="$HOME/ik_llama-r820/build-cpu/bin/llama-server"
mkdir -p "$HOME/qwen_bench_logs"

GGML_NUMA_PLACE=1 GGML_NUMA_BLOCKED=1 \
"$BIN" \
  -m "$MODEL" \
  -t 32 -tb 32 \
  -c 32768 \
  --numa distribute \
  --no-mmap \
  --jinja \
  -ngl 0 \
  --host 127.0.0.1 \
  --port 18089 \
  2>&1 | tee "$HOME/qwen_bench_logs/server_$(date +%Y%m%d_%H%M%S).log"
```

This process is intended to stay running in terminal A. On this large Q8 model, the earlier measured warmup was approximately 203 seconds; do not assume today's load time is identical. Use a second terminal for the steps below. If the binary rejects a flag, check `"$BIN" --help` and preserve the exact error rather than changing several options at once.

## 7. Confirm the API is ready

In terminal B on the R820:

```bash
curl --max-time 5 -sS -i http://127.0.0.1:18089/health
curl --max-time 5 -sS http://127.0.0.1:18089/v1/models | jq
pgrep -a -x llama-server
ss -ltnp | grep ':18089 '
```

Wait until `/health` reports ready before starting measurement. Note that `curl -i` includes HTTP headers; do not pipe it to `jq`.

## 8. Test the model and read prompt/generation speed

The native `/completion` route reports separate prompt-processing and token-generation `timings` in supported builds. If your fork returns different field names, inspect the raw JSON once.

```bash
curl -sS --max-time 600 http://127.0.0.1:18089/completion \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "Write exactly 150 words about how NUMA placement affects memory bandwidth on multisocket Xeon servers.",
    "n_predict": 256,
    "temperature": 0,
    "seed": 42,
    "cache_prompt": false,
    "stream": false
  }' | jq '{
    response_tokens: .tokens_predicted,
    prompt_tokens: .tokens_evaluated,
    prompt_tps: .timings.prompt_per_second,
    generation_tps: .timings.predicted_per_second,
    timings: .timings,
    error: .error
  }'
```

For fair comparisons: use **the same prompt bytes, generated-token target, seed, context size, model, quantization, sampling, process count, and run order**, and record whether a stop token cut the generation short. Run one warmup before measuring.

## 9. Three-run live-server benchmark (median + CSV evidence)

Paste this as a single block in terminal B. It uses the already-running server and does *not* load a second 180+ GiB model. It saves every response's reported speeds and token counts.

```bash
cat > /tmp/r820_live_bench.py <<'PY'
#!/usr/bin/env python3
import csv, datetime, json, os, statistics, time, urllib.request

url = 'http://127.0.0.1:18089/completion'
prompt = ('Describe the invariants of a concurrent work queue, deadlock prevention, '
          'and how to test a multithreaded implementation. ') * 12
payload = dict(prompt=prompt, n_predict=256, temperature=0,
               seed=42, cache_prompt=False, stream=False)
results = []
for index in range(4):  # 0 = warmup, 1..3 = measured
    request = urllib.request.Request(url, data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'}, method='POST')
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=900) as resp:
        data = json.load(resp)
    elapsed = time.perf_counter() - started
    timings = data.get('timings') or {}
    row = dict(run=index, warmup=(index == 0), elapsed_s=round(elapsed, 3),
        prompt_tokens=data.get('tokens_evaluated'),
        generated_tokens=data.get('tokens_predicted'),
        prompt_tps=timings.get('prompt_per_second'),
        generation_tps=timings.get('predicted_per_second'),
        stop=data.get('stop_type') or data.get('stop'))
    if data.get('error'):
        raise RuntimeError(data['error'])
    results.append(row)
    print(json.dumps(row), flush=True)

stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
output = os.path.expanduser(f'~/qwen_bench_logs/bench_{stamp}.csv')
os.makedirs(os.path.dirname(output), exist_ok=True)
with open(output, 'w', newline='') as fp:
    writer = csv.DictWriter(fp, fieldnames=results[0].keys())
    writer.writeheader(); writer.writerows(results)
measured = results[1:]
for metric in ('generation_tps', 'prompt_tps', 'elapsed_s'):
    values = [float(r[metric]) for r in measured if r[metric] is not None]
    print(f'{metric}: median={statistics.median(values):.3f}' if values else f'{metric}: unavailable')
print('Saved:', output)
PY
python3 /tmp/r820_live_bench.py
```

**Interpretation:** the `timings` fields are measured by the server. The outer `elapsed_s` includes request overhead. A short or early-stopped generation can bias tokens/sec; compare token counts as well as speed. Three measurements establish a local median, not a statistically strong performance claim.

## 10. Optional offline llama-bench

`llama-bench` is an independent benchmark executable. It loads its own model, so **stop the live server first** or you may run out of memory and invalidate the comparison.

```bash
# First stop terminal A's server with Ctrl-C, then confirm:
pgrep -a -x llama-server || true

BENCH="$HOME/ik_llama-r820/build-cpu/bin/llama-bench"
MODEL="$HOME/models/Qwen3.8-Flash-Next-GGUF/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf"
"$BENCH" --help | head -80
# Common flags below; verify support in the installed fork's --help.
GGML_NUMA_PLACE=1 GGML_NUMA_BLOCKED=1 \
"$BENCH" -m "$MODEL" -t 32 -p 512 -n 128 -r 3
```

`llama-bench` prompt processing (`pp512`) and generation (`tg128`) are **not** the same workload or methodology as the live-server `/completion` benchmark. Do not combine their numbers in a single median. See the [llama-bench documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md).

## 11. Compare new build vs. golden build

Repeat Sections 5–9 changing **only** `BIN` between:

```bash
BIN="$HOME/ik_llama-r820/build-cpu/bin/llama-server"        # golden
BIN="$HOME/ik_llama-r820/build-cpu-repro/bin/llama-server"  # new experiment
```

Save for each run: git SHA, git branch/remote, full launch command, `llama-server --version`, model filename and shard checksums, number of active server processes, `/proc/sys/kernel/numa_balancing`, CPU governor, NUMA placement (`numastat -p <PID>`), prompt TPS, generation TPS, elapsed time, generated-token count, and log/CSV path. Capture NUMA and RSS while the process is running:

```bash
PID="$(pgrep -x llama-server | head -1)"
[ -n "$PID" ] && numastat -p "$PID"
[ -n "$PID" ] && ps -p "$PID" -o pid,%cpu,%mem,rss,etime,args
```

Do not treat a higher one-off TPS as a verified improvement. Require repeated runs, matching build provenance, and the same prompt and server settings.

## 12. Existing interactive benchmark console

Your earlier interactive console is reported at:

```bash
sudo -v
python3 ~/r820_bench_tui.py
```

Previously used controls included `s` for snapshot and `b` for benchmark. If that exact file is missing, find it before recreating anything:

```bash
find "$HOME" -maxdepth 3 -name 'r820_bench_tui*.py' -print
```

The TUI's earlier **exactly one listening llama-server** guard is intentional; Section 5 ensures a clean launch. Do not start a duplicate server from the TUI while terminal A's server is running.

## 13. Troubleshooting

| Symptom | Check / action |
|---|---|
| `Address already in use` | `ss -ltnp | grep ':18089 '`; stop the existing listener before launching. |
| `llama-server` duplicated | `pgrep -a -x llama-server`; stop all intentionally before comparative runs. |
| Missing shard | `ls -lh "$(dirname "$MODEL")"/*.gguf`; ensure all six parts exist. |
| Very slow model loading | Check free RAM, swap activity, NUMA distribution, and log; Q8 is large. |
| 100% CPU but weak TPS | Check NUMA mode, governors, thermal throttling, active processes, prompt length, and quantization. |
| `Illegal instruction` | Rebuild on the R820 with CPU-native autodetection; do not force AVX-512/F16C. |
| CMake can't find OpenBLAS | `sudo apt-get install libopenblas-dev`; compare with a separate BLAS-off test build. |
| API returns non-JSON | Use `curl -i .../health` first; confirm the port is `llama-server`, not a reverse proxy or web UI. |
| `llama-bench` fails OOM | Shut down `llama-server` before starting the separate benchmark executable. |
| New build slower than original | Diff the CMake caches, git SHA, environment and exact launch arguments before tuning. |

## Reference material

- [ikawrakow/ik_llama.cpp (source)](https://github.com/ikawrakow/ik_llama.cpp)
- [ik_llama.cpp build documentation](https://github.com/ikawrakow/ik_llama.cpp/blob/main/docs/build.md)
- [ik_llama.cpp parameter documentation](https://github.com/ikawrakow/ik_llama.cpp/blob/main/docs/parameters.md)
- [llama.cpp server API reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- [llama-bench instructions](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)

*Runbook assembled November 28, 2026. Recorded R820 results are historical observations, not freshly reproduced measurements. Build/source provenance must be captured before making comparisons.*
