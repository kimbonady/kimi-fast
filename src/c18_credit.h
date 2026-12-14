#pragma once
#include <cstdint>

#if KIMI_C18_CREDIT && (KIMI_C18_CREDIT != 1 || !KIMI_AST_STAGE_CREDIT || !KIMI_AST_PAGE_VOTE)
#error "C18 requires the staged draft and the page-aware replica vote"
#endif

namespace kimi::c18 {

// These are components of the original lazy estimate, never adjustments
// to the node ceiling, pool plan or retained replica allocation.
struct Charges {
    uint64_t legacy = 0;
    uint64_t wide = 0;

    template<class Engine>
    uint64_t outstanding(const Engine& e, bool valid, bool turbo_requested, uint64_t due) const {
        if (!valid || turbo_requested || e.turbo || !e.sharded_kv || !e.use_prefill_v7 ||
            e.pf_ws.initialized || e.pf_ws.dev_ptr || !e.state_dev_ptr ||
            legacy != (210ull << 20) || wide != e.kda_states.size() * e.wide_kda_extra_per_layer ||
            legacy > due || wide > due - legacy) return due;

        // v7 is fixed in read_options. Both chunk dispatchers return through
        // v7 even on error. Both C1 workspace checks follow the same flag, so
        // the legacy 256-row allocation cannot follow this vote. The wide KDA
        // extension lives inside state_dev_ptr before the MemAvailable sample.
        return due - legacy - wide;
    }
};

}  // namespace kimi::c18
