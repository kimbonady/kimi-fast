# Run-time policy file and step trace

Two host-side build switches, both default `0` (a build without them is the plain `stack/v160` library; with them on,
the device code is unchanged too: `cuobjdump -sass` of `build/libkimi_fast.so` is identical once the
`_GLOBAL__N__<hash>_` names are normalised).

| Switch | Run time | Agreement |
|---|---|---|
| `KIMI_POLICY_FILE` | `KIMI_FAST_POLICY=<path>` or `kimi-serve --policy-file <path>`, on every rank | decision-policy bit 31, then the `KIMIPL01` record after the digest |
| `KIMI_STEP_TRACE` | `KIMI_FAST_TRACE=<path>` or `kimi-serve --step-trace <path>`, rank 0 only | none (no decision reads it) |

```
make -j14 build/libkimi_fast.so 'EXTRA_CXXFLAGS=-DKIMI_POLICY_FILE=1 -DKIMI_STEP_TRACE=1'
```

## Policy file (`src/kimi_policy.h`)

One `key=value` per line, `#` starts a comment. Keys not given keep their compiled value, which is today's constant,
so a `KIMI_POLICY_FILE` build without a file (or with an empty one) takes exactly the decisions of the build without
the switch. Unknown or repeated keys, malformed numbers, values out of range and the cross-field rules (cost pairs
must keep the step positive at one row, `min_rows`, `low_conf_rows` <= `default_rows` <= `max_rows` <= 16, dynamic K
breakpoints increasing by more than twice the hysteresis) fail the boot with the line and the reason.

| Key | Default | Meaning |
|---|---|---|
| `horizon.step_ms`, `horizon.row_ms` | 94.6, 7.0 | C=1 verify cost at `default_rows` launched rows, and per launched row (`KIMI_HORIZON_STEP_MS` / `_ROW_MS`) |
| `horizon.turbo_step_ms`, `horizon.turbo_row_ms` | 75.3, 4.05 | the same under `--turbo` Foveated-EDV |
| `horizon.default_rows`, `low_conf_rows`, `min_rows`, `max_rows` | 6, 4, 3, 12 | rows without decisive evidence, with a weak confidence head, the early-exit floor, the extension ceiling (<= 16) |
| `horizon.low_conf`, `horizon.deep_conf` | 0.35, 0.80 | confidence-head gates (depth 1; product of depths 1..3) |
| `horizon.exit_ref_p`, `entry_ref_p`, `floor_ref_p` | 0.12, 0.35, 0.22 | survival gates at the 7.0 / 94.6 reference ratio; each cost pair scales them by its own ratio |
| `dynk.start_level` | 2 (75 %) | `--turbo` adaptive dynamic K: level of a new sequence (fixed-level builds refuse another value) |
| `dynk.initial_ema` | 200 | starting EMA, hundredths of accepted draft tokens |
| `dynk.half_life` | 8 | EMA half-life in committed steps |
| `dynk.break.0` .. `dynk.break.4` | 145 180 218 257 295 | level breakpoints, hundredths of accepted drafts |
| `dynk.hysteresis` | 8 | dead band around each breakpoint |
| `wide.*` | reserved | the wide-copy bet section (survey brief 1); this build refuses the keys |

Rank 0 prints every value (`[kimi_fast r0]   horizon.row_ms=7`) and `policy hash=0x...`; the other ranks print the
hash. The record (magic `KIMIPL01`, version, size, then the values, little endian, no padding) is compared byte for
byte after the startup digest; a follower that differs logs `Startup config policy MISMATCH` and one line per
differing knob, and the mesh does not start. The record stays out of the NVMe prefix-cache key: the horizon changes
only verify shape, and dynamic K acts only under `--turbo`, whose cache entries are already separate.

Example (the defaults; `bench/test_policy_host.cpp` pins its hash `0x74fc579d05511115`):

```
horizon.step_ms=94.6
horizon.row_ms=7
dynk.break.2=218
```

## Step trace (`src/kimi_trace.h`)

Rank 0 writes one binary record per sequence per `kimi_fast_batch_step` call, plus a request record at every acquire
and release. The engine thread assembles records into a 256 KiB buffer; a writer thread does the I/O (a buffer is
handed over when full or two seconds old; more than 64 MiB waiting for the disk drops buffers and the close line
counts them). At shutdown rank 0 logs `step trace closed: <records>, <bytes>, <dropped>, <steps>, <us> per step
assembling records`. `scripts/step_trace_dump.py` reads the format (table, aggregates, `--jsonl`, `--check`).

Header (64 bytes): `KIMITRC1`, version 1, header size, policy hash (0 without `KIMI_POLICY_FILE`), build id (FNV-1a
of this rank's startup digest), wall-clock start, switch bits (policy file, horizon bands, `--turbo`, policy loaded
from a file), world size, drafter B / W / D. Records start with `{u16 type, u16 bytes}`.

STEP (type 1, 72 bytes + 16 per candidate + 4 per token): step counter, steady-clock end time and wall time of the
step call (us), sequence slot, context position before the step, path (plain, narrow, SAM bypass, wide copy,
batched, prefill), sequences in the step, verify rows, accepted drafts, the rows the horizon chose and its band,
dynamic K level, flags (static buckets, confidence head, finished, `--turbo` pricing, deep chain, error), recycled and
SAM-added rows, SAM row mask, the modelled tokens per ms of the chosen and of the default horizon, the confidence head
at depths 1..3, the wide-copy proposal (source, held, match, rows); then the candidates and the committed tokens.
C=1 narrow steps carry the drafter's tree before the horizon trim (token, parent, depth, verified-prefix bit, path
probability, drafter probability, top-2 margin, calibrated acceptance; f16), SAM-bypass steps the SAM tree before the
trim, batched decode steps the verified per-sequence tree. With the committed tokens a replay decides, at T=0 in the
default mode, which candidate path any narrower or (within the candidates) wider verify would have accepted.

REQ (type 2, 48 bytes): slot, time, acquire or release, prompt tokens, prefix-cache hit, generated tokens, budget,
temperature, FNV-1a of the prompt ids.

Not recorded: queue depth and arrival times (not visible to the engine; needs the `CTRL_BATCH_STEP` word), per-level
dynamic K keep counts (device side), IRLS refits (reproducible from the trace by `irls_replay`).

Cost: assembling a C=1 step (12-candidate capture, record, hand-off) takes about 0.1 us on the host test
(`build/host/test_step_trace`); with the horizon's J evaluation and the per-sequence bookkeeping the estimate is under
2 us per step, against 75-125 ms steps. About 270 bytes per C=1 step (~3 MB per RealMark lane).

```
KIMI_FAST_TRACE=/tmp/arm.ktrace ...            # or kimi-serve --step-trace /tmp/arm.ktrace (rank 0)
python3 scripts/step_trace_dump.py /tmp/arm.ktrace --limit 20
python3 scripts/step_trace_dump.py /tmp/arm.ktrace --jsonl /tmp/arm.jsonl
```
