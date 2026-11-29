# DDR3 512GB 4xXEONV2 CPU inference reproducibility kit on Dell R820 Poweredge

A **GitHub-ready collection of scripts and technical notes** for the Dell PowerEdge R820's locally customized `ik_llama.cpp` checkout. Documents AVX1/F16C compatibility, IQK kernels, graph-allocation-plan reuse, four-node NUMA placement, safe server startup, and reproducible throughput measurements.

**Scope:** Scripts and docs only. **This does not include the proprietary/private local source modifications, the customized server binary, or model weights.** The documented `ik_llama.cpp` base is `bdebfb6a0e8f92fc390e530a820bc245210d86db` from `/home/user/ik_llama-r820`, whose recorded `origin` is another local repo, `/home/user/ik_llama.cpp`. Public upstream is [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp); that upstream plus this kit is **not enough** to reproduce the user's custom binary. The modifications must be separately exported/reviewed/licensed before public publication.

## Observed versus not yet verified

| Item | Evidence status |
|---|---|
| Ivy Bridge CPU (AVX1/F16C, no AVX2/FMA) | Observed from server/compiler logs |
| Custom AVX1 IQK shim, GEMM, GEMV and software F16C headers | Present in local source; contents not redistributed here |
| `GGML_IQK_AVX1_SIMDE` CMake option | Seen in source patch; **golden build option value unknown** |
| Golden `llama-server` build 5145, commit prefix `bdebfb6a` | Observed |
| `GGML_NUMA_PLACE=1 GGML_NUMA_BLOCKED=1` startup | Observed |
| 918 tensors, 133.4 GB NUMA-placed | Runtime log |
| Flash-Next Q8_0 measured 12.450 gen t/s median on Nov 24 | Historical reported benchmark; not re-run here |
| Flash-Next Q8_0 measured 9.21 gen t/s on Nov 28 | Observed on a different request workload; **not comparable** |
| 14–14.5 gen t/s later discussion | **Not independently recovered** |
| Qwen3-Coder-30B-A3B-Instruct Q8_0 | **31.765 generation t/s** and **80.894 prompt t/s** median on Nov 28. Five measured runs followed one warm-up. |

## Requirements

Ubuntu Linux, Bash, Git, CMake, C/C++ toolchain, `ss` (iproute2), `curl`, Python 3.10+, optional `jq`, `numactl` and `numastat`. Benchmarks use only the Python standard library. Commands are designed for **the dedicated R820**, not general machines.

## Quick start

```bash
# On your R820, after placing this repo in ~/r820-inference-kit:
cd ~/r820-inference-kit
bash scripts/audit.sh               # read-only: source, host, model, binary inventory
bash scripts/snapshot-source.sh    # preserve dirty diff, untracked headers and golden binary

# Confirm separate, independent backup of your original source tree BEFORE compiling.
CONFIRM_SNAPSHOT=YES bash scripts/build-candidate.sh  # isolated build-cpu-candidate

# Check no other inference workload needs the server. Launch in terminal A.
# Existing server -> refuses unless STOP_EXISTING=1 is explicitly supplied.
STOP_EXISTING=1 bash scripts/launch.sh flash

# Terminal B, after /health reports OK:
python3 bench/run.py --model flash --runs 3 --warmups 1 --predict 256
```

**Never run `git reset`, `git clean`, or `git pull` against the customized source tree while recovering the build.** `build-cpu/` is the known-good directory; only compile into `build-cpu-candidate/` or another separate directory. Do not publish snapshots/patches automatically: they may contain unrelated source, credentials, and third-party code.

## Running the smaller Coder model

The November 28 retest used the patched `build-cpu` server with 32 generation threads, 32 batch threads, a 32,768-token context, and zero GPU layers. The server used `--numa distribute --no-mmap` with `GGML_NUMA_PLACE=1 GGML_NUMA_BLOCKED=1`. Linux automatic NUMA balancing was off (`kernel.numa_balancing=0`).

| Qwen3-Coder-30B result | Prompt t/s median | Generation t/s median | Generation t/s range |
|---|---:|---:|---:|
| November 28 retest | **80.894** | **31.765** | 31.016–31.794 |
| Earlier November 28 run | 78.452 | 28.904 | — |

The retest used one warm-up and five measured requests to `/completion`, each generating 128 tokens. It used the prompt “Explain the design of a high performance distributed database in detail.”, temperature 0, seed 42, prompt caching disabled, and EOS ignored. Median generation throughput was about 9.9% higher than the earlier run.

To run a fresh Coder benchmark with this repository's runner:

```bash
# Terminal A. Start the server with no other inference workload active.
STOP_EXISTING=1 bash scripts/launch.sh coder

# Terminal B. Run after /health reports OK.
python3 bench/run.py --model coder --runs 5 --warmups 1 --predict 128
```

The repository runner uses its own default prompt and can stop at EOS. Record the workload and generated token count before comparing it to the retest. The measured 32/32 profile is a Coder baseline. A separate thread and placement sweep would be needed to establish Coder's best settings.

## Example one-variable experiments

```bash
# First, capture an independent result with the unchanged golden binary.
STOP_EXISTING=1 bash scripts/launch.sh flash
python3 bench/run.py --model flash --label golden-32t

# After stopping the server, change ONLY the thread count:
THREADS=16 BATCH_THREADS=16 STOP_EXISTING=1 bash scripts/launch.sh flash
python3 bench/run.py --model flash --label test-16t

# Compare summary files (paths returned by the benchmark runner):
python3 bench/compare.py ~/r820-bench-results/*/summary.json
```

No benchmark script restarts the server, changes CPU governors, pins processes, or modifies `kernel.numa_balancing` automatically. To reproduce the historical test condition, record and, if appropriate, separately set the host-wide setting: `cat /proc/sys/kernel/numa_balancing` followed by `sudo sysctl -w kernel.numa_balancing=0`. Restore the previous value afterward.

## Artifacts and safety

- `scripts/audit.sh`: captures source status, build cache, binary hash, CPU/NUMA details and process placement into a local results directory.
- `scripts/snapshot-source.sh`: preserves dirty source diff, untracked files and known-good binary **outside GitHub**; this is an evidence snapshot, not a full backup.
- `scripts/build-candidate.sh`: separate CPU-only build; `SIMDE_SETTING=ON` is **not recommended until** the golden cache and dependencies are checked.
- `scripts/launch.sh`: stops existing servers only with explicit `STOP_EXISTING=1`; verifies no surviving process/port before starting.
- `bench/run.py`: one warmup plus three fixed-prompt requests, captures raw JSON, server timings, wall time, tokens, CSV and median summary; errors rather than silently mislabeling Coder/Flash.
- `bench/compare.py`: read-only side-by-side comparison; leaves missing measurements as unknown.
- `docs/BUILD_PIPELINE.md`: complete build and rollback notes based on the supplied logs.
- `examples/benchmark-matrix.csv`: **unmeasured experiment plan**, not claimed results.

### Interpretation caveats

The `/completion` endpoint may return EOS before the requested token cap. Compare generated token counts, warm/cold cache behavior, version, input prompt, model identity, thread affinity, NUMA mode, and quantization. Server-reported `timings` and log `slot print_timing` are more useful than dividing total wall time by generated tokens. For fairness, rerun both binaries with the same conditions instead of treating separate historical requests as an A/B test.

### Publishing responsibly

This kit's helper scripts and original documentation are provided under MIT; **the underlying custom `ik_llama.cpp` fork remains subject to its upstream license** and any licenses governing included third-party headers. A GitHub repo with only this package is a documentation/benchmark harness—not a reproducible source fork. To publish the custom implementation itself, audit the patch, untracked AVX1 headers, original licenses and relevant attribution first.
