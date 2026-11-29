# R820 customized `ik_llama.cpp` — source-to-benchmark build pipeline

**Prepared:** 2026-11-28  
**Target:** Dell PowerEdge R820, Ubuntu 24.04.5, Ivy Bridge Xeon E5 v2, four NUMA nodes, CPU-only inference.  
**Purpose:** Preserve and reproduce the *existing customized fork*, build a new binary without damaging the working one, verify model/tool operation, and run controlled throughput comparisons.

> **Status legend:** **Observed** = directly supported by supplied terminal output; **Reported baseline** = earlier recorded benchmark, not repeated in this document; **Needs verification** = source/build detail not yet captured. **Never `git reset`, `git clean`, `git pull`, or build in `build-cpu/` during recovery.** The checkout contains modified tracked files and four untracked custom headers.

## 0. Recovered provenance and what was customized

| Property | Status | Evidence |
|---|---|---|
| Working checkout | **Observed** | `/home/user/ik_llama-r820` |
| Base commit | **Observed** | `bdebfb6a0e8f92fc390e530a820bc245210d86db` (`convert : add MiniMax-M3 and M3.1 (#2793)`) |
| Origin | **Observed** | Local path `/home/user/ik_llama.cpp`, not a public remote URL |
| Known binary | **Observed** | `build-cpu/bin/llama-server`, reports build `5145`, commit `bdebfb6a` |
| CPU ISA | **Observed** | `-march=native` = `ivybridge`; AVX/F16C present; AVX2/FMA absent |
| AVX1 compatibility source | **Observed** | `iqk_avx1_shim.h`, `iqk_avx1_f16c.h`, `iqk_avx1_gemm.h`, `iqk_avx1_gemv.h` (untracked) |
| SIMD CMake option | **Observed in source** | `GGML_IQK_AVX1_SIMDE`, default `OFF`; forces inclusion of `iqk_avx1_shim.h` when enabled |
| SIMD option active in working binary | **Needs verification** | Read `build-cpu/CMakeCache.txt` and actual compiler flags |
| NUMA tensor placement | **Observed in runtime** | `NUMA-placed 918 tensors, 133.4 GB, in 137.1 s` |
| Runtime distribution flags | **Observed in successful launch** | `GGML_NUMA_PLACE=1 GGML_NUMA_BLOCKED=1`, `--numa distribute` |
| Allocator-plan caching | **Observed in source diff** | `GGML_GALLOCR_MAX_PLANS 8`, shape signature and reuse logic in `ggml-alloc.c` |
| 2026-11-24 generation baseline | **Reported baseline** | median **12.450 t/s**, approximately **22.065 prompt t/s**, 32 threads |
| 2026-11-28 observed request | **Observed** | **9.21 generation t/s**, **28.34 prompt t/s**; different workload, not a controlled regression |
| ~14–14.5 t/s claim | **Unverified record** | Discussed later; exact flags, run and logs not recovered |

**Important distinction:** The four AVX1 headers include compatibility text for *Sandy Bridge* (which lacks F16C); the running R820 is **Ivy Bridge** and has F16C. Do not automatically turn on the software F16C fallback. Likewise, `#define __AVX2__ 1` in a force-included shim is a compatibility dispatch technique, **not proof the CPU executes AVX2 instructions**; inspect the binary and test before deployment. The large CUDA modifications in the checkout may be unrelated to this CPU build.

## 1. Preserve evidence before any build

The following keeps the complete dirty working tree (including untracked files) and separately archives the known-good executable. It does **not** stop inference or edit source.

```bash
set -euo pipefail
SRC="$HOME/ik_llama-r820"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/r820_build_provenance/$STAMP"
mkdir -p "$OUT"

# Archiving full tree may be very large if build outputs are included.
# Keep it if disk space permits; check available space first.
df -h "$HOME"
tar -czf "$OUT/ik_llama-r820-full-tree.tar.gz" -C "$HOME" ik_llama-r820

# Explicit working-tree evidence, including untracked file names.
git -C "$SRC" status --short > "$OUT/git-status.txt"
git -C "$SRC" log -1 --format='%H %ci %s' > "$OUT/base-commit.txt"
git -C "$SRC" remote -v > "$OUT/remotes.txt"
git -C "$SRC" diff --binary > "$OUT/tracked-changes.patch"
git -C "$SRC" ls-files --others --exclude-standard > "$OUT/untracked-paths.txt"

cp -a "$SRC/build-cpu/bin/llama-server" "$OUT/llama-server-known-good"
sha256sum "$SRC/build-cpu/bin/llama-server" "$OUT/llama-server-known-good" > "$OUT/binary-sha256.txt"
[ ! -f "$SRC/build-cpu/CMakeCache.txt" ] || cp "$SRC/build-cpu/CMakeCache.txt" "$OUT/CMakeCache-known-good.txt"
"$SRC/build-cpu/bin/llama-server" --version > "$OUT/binary-version.txt" 2>&1 || true
printf 'Snapshot: %s\n' "$OUT"
```

If the full checkout archive is impractically large, **do not skip protection**: at minimum archive the `.git` directory, tracked patch, four untracked AVX1 headers, CMake cache, and executable. Preserve the full tree on a separate disk when possible. The `tracked-changes.patch` alone **does not include untracked headers**.

## 2. Audit actual working build flags (read-only)

```bash
cd ~/ik_llama-r820
printf '%s\n' '=== BASE COMMIT / STATUS ==='
git rev-parse HEAD
git status --short
printf '%s\n' '=== KEY CMAKE FLAGS ==='
grep -E '^(GGML_(IQK_AVX1_SIMDE|IQK_MUL_MAT|NATIVE|AVX|AVX2|FMA|F16C|BLAS|OPENMP|CUDA)|CMAKE_BUILD_TYPE):' \
  build-cpu/CMakeCache.txt || true
printf '%s\n' '=== COMPILER FLAGS ==='
find build-cpu -name flags.make -exec grep -hE '^(C_FLAGS|CXX_FLAGS) =' {} + | sort -u
printf '%s\n' '=== BUILD IDENTIFIER ==='
build-cpu/bin/llama-server --version
printf '%s\n' '=== GIT DIFF SUMMARY ==='
git diff --stat
```

**Stop condition:** If `build-cpu/CMakeCache.txt` is absent, the executable still exists but its exact CMake configuration is not established. Do not infer it from the source's `option(... OFF)` default. Collect the compile commands or inspect binaries separately.

## 3. Dependencies and CPU instruction preflight

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build git pkg-config \
    libcurl4-openssl-dev numactl curl jq python3
lscpu | grep -E 'Model name|Socket\(s\)|NUMA node\(s\)|CPU\(s\)|Thread\(s\) per core'
gcc -march=native -Q --help=target 2>/dev/null | \
    grep -E 'march=|mtune=|mavx2|mavx\s|mf16c|mfma\s'
numactl --hardware
```

The observed R820 has **AVX=1, F16C=1, AVX2=0, FMA=0**. A build flag that requires AVX2/FMA can produce `Illegal instruction` despite compiling elsewhere. Never use `-mavx2` or `-mfma` on this host. The `GGML_IQK_AVX1_SIMDE` option requires SIMDe headers: verify their availability and the existing implementation's includes before enabling it.

## 4. Compile in an isolated directory — never overwrite golden build

**Candidate reproduction, not a claimed exact rebuild.** Use the current customized source and create a new build directory. The current checkout may contain unrelated experiments; building it reproduces *today's working tree*, not necessarily the exact source of the golden binary.

```bash
set -euo pipefail
cd "$HOME/ik_llama-r820"

# First inspect whether SIMDe can be resolved and whether the working build enabled it.
grep -R -n -m 4 'simde/x86\|GGML_IQK_AVX1_SIMDE' \
    ggml/src/iqk/iqk_avx1_shim.h ggml/src/CMakeLists.txt ggml/CMakeLists.txt

grep -E '^(GGML_IQK_AVX1_SIMDE|GGML_NATIVE|GGML_BLAS|GGML_OPENMP):' \
    build-cpu/CMakeCache.txt || true

# Set to the value proven in the golden CMakeCache; do not guess.
# EXAMPLE: change OFF to ON only if its dependencies and build history justify it.
SIMDE_SETTING=OFF

cmake -S . -B build-cpu-repro -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON \
  -DGGML_CUDA=OFF \
  -DGGML_IQK_MUL_MAT=ON \
  -DGGML_IQK_AVX1_SIMDE="$SIMDE_SETTING"

# 4-8 parallel compilation jobs are a conservative starting point; tune for RAM/load.
cmake --build build-cpu-repro --parallel 8
build-cpu-repro/bin/llama-server --version
sha256sum build-cpu/bin/llama-server build-cpu-repro/bin/llama-server
```

If the build fails with missing SIMD headers or intrinsic incompatibility, **save the first compiler error** and inspect the shim/dispatch code. Do not add `-mavx2`, force `__AVX2__` globally, or alter `build-cpu/` to make it compile. If the old cache proves `GGML_IQK_AVX1_SIMDE=ON`, install/locate the compatible SIMDe include package and rerun in a separate directory with that option ON. The observed source adds this option, but **the uploaded log does not establish whether the known-good binary used it**.

For reproducibility, persist the new build cache, compiler version, Git state and binary checksum with the benchmark.

## 5. Verify all model shards and record host conditions

```bash
MODEL_DIR="$HOME/models/Qwen3.8-Flash-Next-GGUF/Q8_0"
MODEL="$MODEL_DIR/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf"
test -f "$MODEL" || { echo "Missing first GGUF shard"; exit 1; }
find "$MODEL_DIR" -maxdepth 1 -name '*.gguf' -printf '%f %s bytes\n' | sort
free -h
numactl --hardware
cat /proc/sys/kernel/numa_balancing
```

Observed loader properties: six GGUF shards, `qwen4exp` architecture, **175.288 GiB** model size, about **179,495 MiB** CPU tensor buffer, 32,768 runtime context, one inference slot. A separate 30 GB `Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf` download in the logs is **not** this Flash Next model; keep the benchmark model identity unambiguous.

## 6. Safe launch preflight — stop all existing `llama-server` instances

**Warning:** This intentionally interrupts running inference. Only run on the dedicated R820 and after confirming nobody is using it. Earlier tests were invalidated by overlapping processes; never proceed until the old server is gone.

```bash
set -euo pipefail
pgrep -a -x llama-server || true
if pgrep -x llama-server >/dev/null; then
  sudo pkill -TERM -x llama-server
  sleep 5
fi
if pgrep -x llama-server >/dev/null; then
  # Some stopped processes require SIGCONT before they can exit.
  sudo pkill -CONT -x llama-server || true
  sleep 2
fi
if pgrep -x llama-server >/dev/null; then
  echo 'ERROR: server remains; investigate process state/ownership before launch'
  pgrep -a -x llama-server
  exit 1
fi
if ss -ltnH 'sport = :18089' | grep -q .; then
  echo 'ERROR: port 18089 already occupied'; exit 1
fi
printf 'Preflight passed.\n'
```

A stale `pgrep -af` result can sometimes match the search command itself; use `pgrep -x llama-server` for the actual process-name check. Avoid unconditional `SIGKILL`; if necessary, investigate and only terminate a proven leftover server.

## 7. Start the known-good server with recorded NUMA controls

**Terminal A:** Launch the *golden* binary first. Disable Linux automatic NUMA balancing only if reproducing the previously tested condition and you accept the host-wide change; record the previous value.

```bash
cat /proc/sys/kernel/numa_balancing
sudo sysctl -w kernel.numa_balancing=0
mkdir -p "$HOME/qwen_bench_logs"
MODEL="$HOME/models/Qwen3.8-Flash-Next-GGUF/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf"

GGML_NUMA_PLACE=1 GGML_NUMA_BLOCKED=1 \
"$HOME/ik_llama-r820/build-cpu/bin/llama-server" \
  -m "$MODEL" \
  -t 32 -tb 32 -c 32768 \
  --numa distribute --no-mmap --jinja -ngl 0 \
  --host 127.0.0.1 --port 18089 \
  2>&1 | tee "$HOME/qwen_bench_logs/golden_$(date +%Y%m%d_%H%M%S).log"
```

The source logs show a launch that successfully reported `NUMA-placed 918 tensors, 133.4 GB, in 137.1 s`. It subsequently served HTTP 200 requests. The known machine may require several minutes to load the model. An earlier mixed command/paste in the terminal was malformed; use the clean command above. Do not assume the source file's model-specific `--chat-template-kwargs` or `--reasoning` behavior without checking the actual binary's `--help`.

## 8. Readiness, runtime validation and smoke test

**Terminal B:**

```bash
curl -sS -i --max-time 10 http://127.0.0.1:18089/health
curl -sS --max-time 10 http://127.0.0.1:18089/props | jq '{model_path, total_slots, n_ctx}'
pgrep -a -x llama-server
ss -ltnp | grep ':18089'
```

After health reports ready, run a **single** simple request without tool definitions. Use `curl -sS` (not `-s`) so transport errors are visible:

```bash
curl -sS --max-time 600 http://127.0.0.1:18089/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain NUMA in two sentences."}],"max_tokens":128,"temperature":0,"stream":false}' \
  | jq '{error, usage, reply: .choices[0].message.content}'
```

Test tool calls separately once ordinary chat works. A model producing text is not proof of valid tool-call JSON; verify function name, structured arguments and the complete response contract. The uploaded log shows the server successfully responded at 9.19–9.27 generation tokens/sec on several November 28 requests, but those were not pinned A/B benchmarks.

## 9. Controlled benchmark protocol

1. Keep the same binary, GGUF SHA256, context length, slot count, thread settings, NUMA mode, CPU governor, sampling parameters and prompt across candidate comparisons.
2. Warm up once; then run **at least three independent repetitions** and report the median and range for prompt processing TPS and generation TPS separately.
3. Prefer a fixed prompt and non-streaming `/completion` endpoint with `cache_prompt:false`, `temperature:0`, and a fixed prediction cap. Do not compare reasoning-heavy chat requests with fixed-token completion benchmarks.
4. Record the server's authoritative `slot print_timing` lines and verify the response's `timings` object when available. Compare generated token counts before comparing throughput.
5. Do one controlled change at a time: thread count, node affinity, NUMA placement mode, or new build. Never run two servers simultaneously.
6. Take a `numastat -p PID` snapshot after model load, and capture core/thread affinity (`taskset -cp PID`, per-thread `ps -L`) and CPU frequency/thermal status.

**Minimal benchmark command (run three times, after warm-up):**

```bash
for i in 1 2 3; do
  echo "===== RUN $i ====="
  curl -sS --max-time 900 http://127.0.0.1:18089/completion \
    -H 'Content-Type: application/json' \
    -d '{"prompt":"Explain NUMA memory locality and how it affects a four-socket CPU server. Give a detailed technical explanation with examples.","n_predict":256,"temperature":0,"seed":42,"cache_prompt":false,"stream":false}' \
    | jq '{tokens_predicted, tokens_evaluated, timings, error}'
done
```

Some forks use different response fields; inspect raw response once if `timings` is missing. Server log measurements are the fallback. If only a short number of tokens are produced, the run is not directly comparable to previous 470/1311-token requests.

**Recommended comparison matrix:**

| Variant | Binary | NUMA | Threads | Purpose |
|---|---|---|---|---|
| A (golden) | `build-cpu` | `GGML_NUMA_PLACE=1 GGML_NUMA_BLOCKED=1`, `--numa distribute`, no `numactl` | 32/32 | Re-establish **12.450 t/s** historical baseline under today's workload |
| B (rebuild) | `build-cpu-repro` | Same as A | 32/32 | Check whether new build preserves throughput and correctness |
| C (affinity experiment) | Golden binary | Same placement, controlled CPU affinity | 32/32 | Isolate scheduler/NUMA locality; **not** assumed faster |
| D (thread experiment) | Golden binary | Same as A | Selected alternative count | Measure contention; avoid simultaneous changes |

Older results to retain for context: `distribute` ~**2.814 t/s**, Linux interleave ~**4.767 t/s**, interleave variants ~**4.79–4.89 t/s**, custom `distribute-both` **12.450 t/s**. These figures came from earlier experiments and may have different load conditions. Never combine them into a new controlled table without reproducing the protocol.

## 10. Capture proof and benchmark artifacts

```bash
OUT="$HOME/qwen_bench_logs/inspection_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
git -C "$HOME/ik_llama-r820" status --short > "$OUT/git-status.txt"
git -C "$HOME/ik_llama-r820" rev-parse HEAD > "$OUT/source-base.txt"
cp "$HOME/ik_llama-r820/build-cpu/CMakeCache.txt" "$OUT/CMakeCache.txt" 2>/dev/null || true
sha256sum "$HOME/ik_llama-r820/build-cpu/bin/llama-server" > "$OUT/server-sha256.txt"
numactl --hardware > "$OUT/numa-hardware.txt" 2>&1
cat /proc/sys/kernel/numa_balancing > "$OUT/numa-balancing.txt"
PID="$(pgrep -x llama-server | head -1 || true)"
if [ -n "$PID" ]; then
  numastat -p "$PID" > "$OUT/numastat-process.txt" 2>&1 || true
  taskset -cp "$PID" > "$OUT/taskset-process.txt" 2>&1 || true
  ps -L -p "$PID" -o pid,tid,psr,pcpu,comm > "$OUT/thread-placement.txt" 2>&1 || true
fi
echo "Saved to $OUT"
```

## 11. Acceptance gates and rollback

A new build is **not accepted as a replacement** until all of these are true:

- It starts on Ivy Bridge without illegal instructions or IQK aborts.
- It identifies all six model shards and completes a real chat request.
- Its tool-calling path meets the intended JSON contract (if used by Prism).
- It completes three stable benchmark repetitions; no large unexplained drop in prompt or generation TPS.
- NUMA placement is observed in logs and per-node process memory statistics.
- `build-cpu/` remains untouched and its checksum matches the preserved known-good binary.
- The exact Git base, worktree patch, untracked files, CMake flags and model identity are archived.

**Rollback:** stop the experimental server; start `build-cpu/bin/llama-server` with the recorded golden flags. Do not copy a new executable over the golden path or reset source. If you changed host-wide NUMA balancing, restore its original recorded value after the experiment.

## 12. Remaining unknowns and next safe action

- The actual `GGML_IQK_AVX1_SIMDE` value in `build-cpu/CMakeCache.txt` was not included in the supplied output (the last grep targeted `build/CMakeCache.txt`).
- The exact source changes compiled into the known binary cannot be proven from the current dirty working tree alone; the binary's commit hash only identifies the base.
- The NUMA tensor-placement function and its thread-to-node mapping have not been fully source-audited.
- The ~14–14.5 t/s later run still needs its archived evidence and exact settings.
- No throughput benchmark of the new Qwen3-Coder-30B model is included; its download is not evidence it was loaded.

**Next safe action:** archive the full current checkout and golden binary; capture the actual `build-cpu/CMakeCache.txt` and `flags.make`; only then reproduce in `build-cpu-repro/`. Compare against a fresh golden baseline with identical prompts and settings.

---

**Source basis:** user-provided R820 SSH log (`Pasted text(3).txt`, 2026-11-28); user-provided Git status and diff-stat output for `/home/user/ik_llama-r820`; historical R820 NUMA benchmark discussion. No remote build, compiler execution, or fresh benchmark was performed while drafting this file.
