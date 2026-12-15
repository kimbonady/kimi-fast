# C=1 shared K2 overlap experiment

This experiment targets the short static greedy verify graph on six ranks. All
four builds use the same local MLP kernels and the same routed collective.
The stock c_dr kernel can already prefetch shared K2 weights. There are two
independent controls to distinguish eliminating this request from moving work.

| KIMI_S18_SHARED | Local K2 depends on | c_dr shared prefetch request |
|---:|---|---|
| 0 (default) | c_dr completion | stock |
| 1 | norm and router/Down completion | stock |
| 2 | c_dr completion | none |
| 3 | norm and router/Down completion | none |

Run `make test-host-s18` for the eligibility matrix and startup/cache comparisons.
Build each arm in a separate clean tree, for example

```sh
make -j2 'EXTRA_CXXFLAGS=$(KIMI_170_DEFAULTS) -DKIMI_S18_SHARED=3' build/libkimi_fast.so
```

All six processes must run the same arm. Bits 31 and 7 of `sam_ready` identify
the early dependency and suppressed prefetch, respectively. Both participate
in the NVMe fingerprint during qualification.

## Dependencies and scope

With RIDES, the main-stream fork follows the combined norm and router/Down.
The fallback path explicitly joins the side router before the fork. The
first event wait gives the side stream a complete `norm_bf16`. The main
stream submits c_dr first. The side stream then submits the unchanged local
MLP, whose private scratch and result buffers are disjoint from c_dr.
A second record/wait on the same event after the local launch keeps AUX
behind both c_dr and the shared output. The original join before c_up
protects reuse in the next layer. Capture errors on the new edges use
the existing launch-error latch.

Only verify capacities 4, 6 and 8 with FP32 routed reduction and split
shared reduction participate. Turbo, stochastic verification, eager
profiling, prefill, dynamic long context and batch use their usual schedules.
The 56/8/56 CTA grids are unchanged. Submission order cannot guarantee
issue order, overlap or free bandwidth. A smaller grid by itself would
omit tiles. A CTA cap would require a separately qualified mapping.

## Hardware decision

1. On a free cluster, use matched builds and a fixed short panel. Compare
   0, 3, 0 first. Check that the selected graph really has the early fork
   and that its K2 first stage can overlap c_dr. The built-in eager profile
   takes the stock path. Use a separate graph timeline capture.
2. Compare token IDs, accepted paths and raw active outputs against stock
   on all ranks. Exercise partially filled buckets, both RIDES and its
   fallback, the transition across 2048 tokens and repeated graph replay.
   Reject any mismatch, failed graph capture or collective error.
3. If there is a signal, rotate all four arms with bracketing controls.
   Compare 1 versus 0 and 3 versus 2 for the scheduling effect, 2 versus 0
   and 3 versus 1 for the prefetch effect. Report paired step time and
   aggregate tokens/s. Include c_dr, experts, AUX, routed reduction and
   c_up in the timeline. Earlier historical trials recovered about 1 ms
   in experts but lost similar time to communication. Check the full step
   and a held-out panel before promotion.

Offline compilation and device-code equality do not establish numerical
identity for concurrent execution or a speedup.
