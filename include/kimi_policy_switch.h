#pragma once
// kimi_policy_switch.h — defaults of the run-time policy build switches (macros only; host and device headers include
// it). Both are host-side: with them 0 (the default) the library is the stack/v160 build.
//
//   KIMI_POLICY_FILE   one run-time parameter file (KIMI_FAST_POLICY=<path>, or kimi-serve --policy-file) for the
//                      decision policies (src/kimi_policy.h): C=1 verify horizon and --turbo adaptive dynamic K today,
//                      with a reserved section for the wide-copy bet. Without a file every value is the compiled
//                      constant. Agreed at startup (decision-policy bit 31 + the "policy" record after the digest).
//   KIMI_STEP_TRACE    rank-0 binary per-step trace for offline replay (KIMI_FAST_TRACE=<path>, or kimi-serve
//                      --step-trace; src/kimi_trace.h, scripts/step_trace_dump.py). Off unless the path is given;
//                      decisions never read it, so it needs no startup agreement.
#ifndef KIMI_POLICY_FILE
#define KIMI_POLICY_FILE 0
#endif
#ifndef KIMI_STEP_TRACE
#define KIMI_STEP_TRACE 0
#endif
#if (KIMI_POLICY_FILE != 0 && KIMI_POLICY_FILE != 1) || (KIMI_STEP_TRACE != 0 && KIMI_STEP_TRACE != 1)
#error "KIMI_POLICY_FILE and KIMI_STEP_TRACE are 0 or 1"
#endif
