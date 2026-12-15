# Benchmarks

The release runs use the same cluster and target weights. The drafter and the steady-state protocol are noted with each
release.

| | |
|---|---|
| **Cluster** | 6× NVIDIA DGX Spark (Blackwell GB10, `sm_121a`), dual-rail 200G ConnectX-7 RoCE via MikroTik CRS812 |
| **Weights** | `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` + `firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5` (`v1.8.0`, `v1.7.0`, `v1.6.0`, `v1.5.2` and `v1.5.1`) or `Inferact/Kimi-K3.1-Pro-DSpark` (`v1.5.0` and earlier) |
| **Tools** | [`knapcio/speedbench`](https://github.com/knapcio/speedbench) `0.3.0` (commit `e95a638`), [`scripts/probe_steady_state.py`](../scripts/probe_steady_state.py), and [`kindlingai/realmark`](https://github.com/kindlingai/realmark) (`ripal-v19`, commit `957f600`; see [realmark.md](realmark.md)) |

Earlier releases: [benchmark history](notes/benchmarks-history.md).

## v1.8.0 measurements

Measured on 14 December 2026 on six DGX Sparks with the k1p5 DSpark drafter.
The measured code has Git tree `47c67617205496332d28649cd58b13cc9182019e` before the release documentation.
All ranks ran the same library and server, built with a plain `make`.
We used the in-memory prefix cache. The control is `v1.7.0` on the same cluster with its release settings.
Order of starts: `v1.7.0` default, `v1.8.0` default (three starts), `v1.8.0 --turbo`, `v1.7.0 --turbo`.
Each value is one run.

### Build

The release library was built with a plain `make` at commit `c627cf9`, with nvcc 13.0.88 and g++ 13.3
for `sm_121a` in an ARM64 container. The build log has no compiler warning or register spill.
The next commit only changes the launcher's default KV pool.

### Single stream

`speedbench` 0.3.0 quick, temperature zero, low reasoning effort, 160 tokens,
30 measured requests and two repeat checks.

| Build | Median tok/s | Geometric mean tok/s | Median first token, ms |
|---|---:|---:|---:|
| `v1.7.0` default | 38.24 | 38.92 | 475.4 |
| `v1.8.0` default | 38.50 | 38.99 | 465.4 |
| `v1.7.0 --turbo` | 46.25 | 46.89 | 470.5 |
| `v1.8.0 --turbo` | 46.63 | 47.20 | 475.6 |

| Category | `v1.7.0` default | `v1.8.0` default | `v1.7.0 --turbo` | `v1.8.0 --turbo` |
|---|---:|---:|---:|---:|
| prose | 38.67 | 38.37 | 44.13 | 44.38 |
| code | 39.28 | 39.27 | 49.11 | 49.71 |
| agentic | 39.87 | 39.74 | 50.95 | 51.64 |
| structured | 47.25 | 47.38 | 54.69 | 55.32 |
| multilingual | 37.77 | 37.67 | 39.47 | 39.95 |
| longctx | 33.70 | 34.20 | 41.01 | 41.04 |

Longer prose, up to 4,096 tokens for each of 18 requests: median decode throughput was
38.12 tok/s by default and 46.50 tok/s with `--turbo`. The four repeats matched in each mode.
There was no same-day `v1.7.0` run. Its published default median was 38.05 tok/s.

### Several requests at once

One wave at each concurrency: all requests start together, with up to 128 output tokens each.
The table shows the total rate while all of them decode.

| Concurrent requests | `v1.7.0` default tok/s | `v1.8.0` default tok/s | `v1.7.0 --turbo` tok/s | `v1.8.0 --turbo` tok/s |
|---|---:|---:|---:|---:|
| 2 | 46.55 | 46.77 | 61.51 | 60.53 |
| 4 | 64.11 | 69.08 | 79.23 | 79.09 |
| 8 | 87.15 | 89.74 | 100.62 | 100.67 |
| 16 | 97.45 | 104.02 | 123.41 | 123.27 |

Median first token at C=2 / 4 / 8 / 16: 0.68 / 1.60 / 2.88 / 6.19 s for `v1.8.0` default
and 0.65 / 1.53 / 2.81 / 6.02 s with `--turbo`. Failures: 0/30 in every run.
All 30 outputs matched `v1.7.0` in each mode.

### Cold and cached prefill

`speedbench longctx` with about 36,000-token prompts, two cold requests and one cached repeat of each.

| Start | Router layers | Prefill tok/s | Cold TTFT, s | Cached TTFT, s | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| `v1.7.0` default | 21/92 | 984.4 | 36.596 | 0.542 | 27.537 |
| `v1.8.0` default | 92/92 | 1027.9 | 35.045 | 0.515 | 28.278 |
| `v1.8.0` default, second start | 92/92 | 1029.9 | 34.978 | 0.518 | 28.367 |
| `v1.8.0` default, 2,097,152-token pool | 33/92 | 986.1 | 36.533 | 0.520 | 28.059 |
| `v1.7.0 --turbo` | 0/92 | 903.8 | 39.857 | 0.539 | 39.755 |
| `v1.8.0 --turbo` | 92/92 | 1035.4 | 34.791 | 0.534 | 40.151 |

`v1.8.0` default used the launcher's 1,835,008-token pool unless noted. The other rows used 2,097,152.
Output digests matched `v1.7.0` on all four requests in every start.

Turbo follow-up turns after a cached prefix (merged prefill): on RealMark lane 1, 42 of 42 planned
follow-ups ran as one merged pass. Time to first token over its 48 requests added up to 68.93 s.
Two Turbo controls from the same night, built without `KIMI_180_TRIAL`, took 108.97 and 109.35 s.

### Verification

| Check | Default | `--turbo` |
|---|---:|---:|
| Quality guard | 30/30 | 30/30 |
| Quick outputs equal to `v1.7.0` | 32/32 | 32/32 |
| Tool names and arguments, HTTP | 8/8 | 8/8 |
| Tool names and arguments, streaming | 8/8 | 8/8 |
| Needles at about 32K and 127K tokens | 5/5 and 5/5 | 5/5 and 5/5 |
| RealMark lane 1, tasks completed / character-exact | 16/16 / 15/16 | 16/16 / 15/16 |
| RealMark reported `valid` | `false` | `false` |
| GLP alpha zero against GLP off | 32/32 quick, 30/30 guard | unmeasured |

The only inexact RealMark task in each run was task 8 (reversing words), as in `v1.7.0`.
Treat the task counts as diagnostic data. The GLP check ran in default mode only.
