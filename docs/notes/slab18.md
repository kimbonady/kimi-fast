# Experimental C=1 two-wave Down and FP32 AllReduce

Off by default. Compile every rank with the same options. The experiment sets
bit 30 of `sam_ready` in the startup vote and keeps it in the cache fingerprint.
It does not enable the old row-oriented `KIMI_MOE_DOWN_PIPELINED` path or modify
MLA. It differs from the earlier CROSS experiment by keeping one communication
slot, reusing the plain fused AllReduce and issuing the second transfer only
after the first completes.

On the existing TP6 short greedy verification graph (FP32, 4/6/8 rows),
each wave computes 14 whole 128-column blocks per local expert group. Both
use the original group/slot order and sign masks. Each fold stores a contiguous
half for **all** graph rows, zeroing padding. The first AllReduce runs on the
existing side stream after shared K2 and its AUX reduction. The second Down
and fold run on main. Before reusing the same slot main waits for the first
AllReduce. Only the second AR gets the existing Up prefetch. RMSNorm reads
the two packed halves in original column order and runs once. No new scratch
allocation. Where only the local SLAB fast path is unavailable, the original
Down produces the full partials before the same pair of folds and transfers.
Other graph shapes and Turbo retain the previous route.

## Offline checks

From the repository root with the simulation tree next to this worktree:

```sh
mkdir -p build
c++ -std=c++17 -Wall -Wextra -Werror -O1 -fsanitize=address,undefined bench/test_slab18_host.cpp -o build/test_slab18_host
build/test_slab18_host
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../kimi-sim-v2 python3 bench/slab18_replay.py
make -j2 'EXTRA_CXXFLAGS=$(KIMI_170_DEFAULTS) -DKIMI_B18_SLAB=1 -DKIMI_C1_SHORT_UNFUSED_CHECK=1' build/libkimi_fast.so
```

The host test checks the actual address functions using 291 group counts
and 21 active-row cases. It cannot verify CUDA math or communication.
The replay uses the hash-checked TRC1/OBTC capture and the simulation
library's graph reader. It includes 36 steps, six ranks and 92 layers,
19,872 rank-local intervals in all. Average FP32 AR durations for 4, 6 and
8 rows were 50.47, 56.42 and 67.73 µs. There is no 2-row control in TRC1.
In 577 intervals AUX ran past the projected first-fold completion.

For each local interval let S be SLAB duration, D the time from SLAB start
to AR start, A the original AR duration and U the end of AUX relative to SLAB
start. Assume equal Down times and assign the original fold tail to wave 1.
With fixed fraction f of AR time, each half costs H = A(1 + f)/2. The model
returns D + A − [max(D, max(D − S/2, U) + H) + H + E]. E is the net
additional cost of the second fold, events, contention and prefetch changes.
Averages are per device window. No cross-device timestamp subtraction.

| Assumed fixed AR fraction | Savings with E = 0 | Savings with E = 3 µs/layer |
| ---: | ---: | ---: |
| 0% | 2.088 ms | 1.812 ms |
| 25% | 1.253 ms | 0.977 ms |
| 50% | 0.326 ms | 0.050 ms |
| 75% | −0.716 ms | −0.992 ms |
| 100% | −1.858 ms | −2.134 ms |

The model breaks even at fixed fractions 58.1%, 51.3% and 44.2% for
E = 0, 3 and 6 µs per layer, respectively. With E = 3 µs, a half-size
AR would need to take less than about 75.6% of the full AR time on average
under this common-fraction assumption.

These are sensitivities of one historical graph. They do not predict
tokens/s. The trace cannot separate fixed communication latency, peer waits
and bandwidth. It also cannot predict occupancy, the change in L2 prefetch
coverage or the timing of the 32 KiB staging threshold.

## Required device checks before considering promotion

First compare one 57,344 B AR with two 28,672 B ARs under overlap at 4 rows.
The two smaller packets use single-stage staging. Repeat for 6 and 8 rows
(43,008 and 57,344 B per half). In the check build use ordinary and compact
packs, test every 4/6/8-row bucket with padding, and require a positive number
of checked bytes and zero mismatches on every rank. The check recomputes
unsplit SLAB, ordinary fold, original AR and RMSNorm before comparing active
FP8 bytes and scales. Require exact answers and committed states versus the
unmodified binary. Check the last short prefill fragment when it uses this
graph. Inspect faults, timeouts and per-bucket AR counts. For timing remove
`-DKIMI_C1_SHORT_UNFUSED_CHECK=1` and bracket each trial with the original
control. Do not combine with earlier shared-expert start until the isolated
measurements support it.
