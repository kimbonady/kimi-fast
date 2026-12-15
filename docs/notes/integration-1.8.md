# 1.8 build switches and experiments

A plain `make` builds the `v1.8.0` profile, `KIMI_180_DEFAULTS`. The 14 flags it adds to the
`v1.7.0` profile are listed in [internals.md](../internals.md#default-build-switches).
This page covers the other compile-time switches from the 1.8 cycle. They are experiments.
They are off by default and are not part of the release profile.
[Weightless GLP](../glp.md) is a separate run-time option for both modes. It is off by default
and no direction file ships with the release.

## Build and verification

Use clean build directories and deploy a matching library and front on every rank.
The examples on this page start from the `v1.7.0` profile, `KIMI_170_DEFAULTS`.
The `v1.8.0` profile sets `KIMI_B18_POLICY=3` with `KIMI_B18_C4=1`, and `KIMI_B18_C4`
requires policy 3, so other policy modes do not build on top of it.
The second example exercises all four B18 patches and the 1.7 policy-file protocol together.
It is intended for integration testing. Use isolated variants for timing.

```sh
make -j3 build/libkimi_fast.so build/test_glp_gpu
make -j3 'EXTRA_CXXFLAGS=$(KIMI_170_DEFAULTS) -DKIMI_B18_POLICY=4 -DKIMI_B18_PREFILL=1 -DKIMI_B18_SLOTS=1 -DKIMI_B18_ALTO=1 -DKIMI_B18_FINCH=1 -DKIMI_POLICY_FILE=1' build/libkimi_fast.so build/test_glp_gpu
```

```sh
make test-host
make test-glp-host
python3 -B bench/test_glp_lab.py
python3 -B bench/replay_b18.py
python3 -B bench/test_b18_host.py
(cd front && cargo test --locked --offline)
```

The Python GLP lab requires NumPy and safetensors. The replay accepts an optional path to
the simulator repository with the local YSF/ASR traces. On a CUDA-free host use the slot
test with the host stubs in both configurations.

```sh
for f in 0 1; do
  clang++ -std=c++17 -D__host__= -D__device__= -DKIMI_B18_SLOTS=$f \
    -Ispec_boost_v7/host_stubs -Iinclude -O1 -fsanitize=address,undefined \
    -fno-sanitize-recover=all bench/test_b18_slots_host.cpp -o build/test_b18_slots_$f &&
    build/test_b18_slots_$f || exit 1
done
```

## Experiment boundaries

| Switch | Scope | First comparison |
|---|---|---|
| `KIMI_B18_POLICY` | Greedy verification. Modes 1 and 2 propose K=2 and K=3. Modes 3 and 6 use scored and round-robin allocation at the same cap. Mode 4 is adaptive. Mode 5 limits wide batches to 28 rows. Mode 3 is in the release profile. | At C=16 compare 0, 6, 3 and 0 again. Repeat at C=8. |
| `KIMI_B18_C4` | With policy 3, scope 1 enables BR3 at four or more decoders in standard mode only. Scope 2 includes Turbo. Zero applies policy 3 from two decoders. Smaller batches use stock allocation and plan synchronization. Scope 1 is in the release profile. | Run `python3 -B bench/test_b18_c4.py`. Check C=2,3 against stock and C=4,8,16 against BR3. |
| `KIMI_B18_SLOTS` | Up to 16 compatible requests per draft launch, still limited to 16 draft rows and 64 pending taps. KV allocation stays fixed. | Compare 0 and 1 at C=16 and K=2. K=3 still requires two full groups before trimming. |
| `KIMI_B18_PREFILL` | Fresh greedy 32–127-token prompts without prefix hits, interleaved with decode. | Compare short waves, mixed lengths and admission refusals. Record TTFT and longest decode gap. |
| `KIMI_B18_ALTO` | Standard TP6, eligible greedy trees, graph sizes 8/10/12/16 or eager rows 17–48. | Check both hint windows with fixed trees. |
| `KIMI_B18_FINCH` | Standard TP6, compatible WEFT15/JET6 graph projections up to 16 rows. | Confirm dispatch and compare BF16 output, including padded graph replays. |

GLP agreement uses separate wire identifiers for serving and collection. The optional
64-byte GLP record follows the existing startup records, including the policy-file
record when compiled in. The collector never opens NVMe. Ordinary GLP and Turbo GLP
have separate directories, keyed further by the effective stack and local pack manifest.
The GLP allocation remains in the fixed RAM charge when KV sizing or Vision admission
changes the page count.

## Testing an experiment

Compare each experiment against a control built from the same tree without it.
Check GLP off against alpha zero separately for standard and Turbo, and use a
synthetic nonzero vector to detect missing or duplicated hooks. Exercise both prefill
streams, page boundaries, cache restarts, vision, C=1, mixed prefill and C=2–16.
Run the [GLP checklist](../glp.md#runtime-and-checks-before-use) before evaluating
a model-specific vector. Test B18 changes one at a time before combining them.

## GLINT, an opt-in short C1 experiment

GLINT splits the 1536 QA and 576 KVA output columns over six ranks. Each rank sends
256 QA and 96 KVA BF16 words per graph row. An AllGather uses the last prefill slot.
The packet is cleared before each step and unpacked only for active rows. Arm 1 runs
G and optional WK together after send. Arm 2 computes WK with the two shards and
runs G on the side stream. Both arms join before the first consumer of G.

The default build leaves this code off. Its scope is the standard packed TP6 RDMA
short greedy verifier at graph widths 4, 6 and 8. Turbo, V7 repack, BF16 c_ms and
other widths retain their normal collectives. The experimental build reserves an
additional 128 KiB per engine, including a separate sharded L2 plan. ALTO2 retains
layout 1 for full-width projections, including B18. GLINT uses layout 2 with ALTO2
and layout 1 without it. Startup agreement uses only sam_ready bits 5 and 28.
The stock build clears both. Ready arms 1 and 2 raise bit 5 or 28 respectively.
Either unavailable arm raises both and issues no gather. The fingerprint strips
the two GLINT bits independently of S18 bit 7 and B18 ALTO and FINCH bits 16 and 17.

Use a separate clean build for each setting. To exercise both batch votes and the
parallel arm together, run

```sh
make -j3 'EXTRA_CXXFLAGS=$(KIMI_170_DEFAULTS) -DKIMI_AST_GLINT=2 -DKIMI_B18_ALTO=1 -DKIMI_B18_FINCH=1' build/libkimi_fast.so test-host
```

For GPU qualification, first add `-DKIMI_L2_PF_WIDE_CHECK=1` to an isolated build
of each arm. Check that all six startup messages agree and enable the expected arm.
Exercise widths 4, 6 and 8 with partial and full rows, compare BF16 projections,
outputs and accepted paths, and include long-context and Turbo fallback checks.
Only then compare uninstrumented arms 2 and 1 against matching controls before
and after. GLINT has no measured performance or parity result.

## Combined build

[Shared K2](s18-shared.md), [two-wave SLAB](slab18.md) and GLINT are off by default.
They can be combined with the [Turbo prefill](p18.md) switches in one build.
The host digest test enumerates 512 wire combinations, including unavailable
GLINT and the switches for both prefill and decode. The combined build is a
link and compatibility test. It has no performance or numerical result.
Benchmark each switch with bracketed controls before combining any gains.

```sh
make -j3 'EXTRA_CXXFLAGS=$(KIMI_170_DEFAULTS) -DKIMI_AST_GLINT=2 -DKIMI_B18_ALTO=1 -DKIMI_B18_FINCH=1 -DKIMI_S18_SHARED=3 -DKIMI_B18_SLAB=1 -DKIMI_P18_ROUTER=1 -DKIMI_P18_FP8=3' build/libkimi_fast.so build/test_startup_digest_host
./build/test_startup_digest_host
```
