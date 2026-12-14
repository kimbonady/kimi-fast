# Partial shared K2 replicas for Turbo prefill

`KIMI_P18_SHARED=1` is part of the `v1.8.0` profile, with `KIMI_P18_ROUTER=1` and `KIMI_P18_SHARED_CAP=92`.
The router prefix switch remains independent. To build it alone on the `v1.7.0` profile:

```sh
make -j2 'EXTRA_CXXFLAGS=$(KIMI_170_DEFAULTS) -DKIMI_P18_ROUTER=1 -DKIMI_P18_SHARED=1' build/libkimi_fast.so test-p18-build
```

All six ranks must use the same build. The standard path is unchanged.
The existing full shared tier with any allowed router prefix still wins.
A new final tier runs only when full shared cannot be admitted. It uses
a fixed-size AND across ranks to select the longest common prefix of
eligible MoE layers, preserving the existing layer order. No router
weights are included in this tier.

The prefix inherits the lower of the plan limit and physical headroom
after future allocations and the 2 GiB floor. It also reserves both
temporary gather allocations rounded separately to 2 MiB (38 MiB total).
A layer retains 27,770,880 bytes of peer data. The final allocation is
page-rounded and checked again against the reduced limit before transfer.
The RAM ledger receives the actual retained allocation. The existing
unanimous OOM cleanup is unchanged. No retry follows a failed allocation
of a full shared tier. A zero prefix keeps the ordinary sharded path.

The vote truncates a copy of the agreed layout. Every bound layer has
all six pointers, the rest have none. The existing per-layer sh_rep()
check selects the row owner fold for both ping-pong and single-pass.
The fold uses FP32 multiply, then FP32 add from zero in rank order.
There are no changes to the chunk schedule, checkpoint positions, FP8
guards, or decode. Bit 20 in the startup copy of pf_v7_chunk_m separates
builds. The disk fingerprint also records the actually bound layers after
the memory vote so different boots cannot casually mix checkpoints.

## Validation

```sh
python3 -B bench/test_p18_shared.py
make build/test_startup_digest_host && ./build/test_startup_digest_host
```

The host test runs the engine vote, byte accounting and layer selection
on six CPU threads with simulated memory, allocation and communication.
It covers page boundaries, unequal budgets, missing layers, OOM, failed
queries, and a missing shard. It does not execute the GPU gather or fold.

For deterministic controls, add `-DKIMI_P18_SHARED_CAP=0` (sharded) or
`-DKIMI_P18_SHARED_CAP=48` (up to 48 layers). The cap only restricts
admission. It cannot force allocation. Compare 0, 48, 0 with identical
Turbo settings and then test uncapped. Verify [p18-shared] actual counts
on all ranks. The existing [ast-prefix] shared field describes whether
the full shared tier fit. A positive actual count with shared=0 is
expected. Check the existing GPU test 8 in the default
prefill test suite for exact fold parity. On TP6 compare cold and warm
36K token IDs, checkpoint restore, quality and elapsed times, with the
same chunk sizes and fallback flags. Require no new memory pressure,
mismatches or inter-rank disagreement after any change to it.
