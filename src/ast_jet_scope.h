#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "l18_finch.h"

namespace kimi {
// Recording is synchronous on one host thread. Match both stream and state so
// neither an unrelated launch nor a nested reference can inherit this choice.
struct AstJetTag {
    cudaStream_t stream{};
    const void* state{};
    uint32_t rows{};
    bool long_c1{};
};
inline AstJetTag& ast_jet_tag() {
    static thread_local AstJetTag current{};
    return current;
}
struct AstJetScope {
    AstJetTag saved;
    explicit AstJetScope(AstJetTag next={}):saved(ast_jet_tag()) { ast_jet_tag()=next; }
    ~AstJetScope() { ast_jet_tag()=saved; }
    AstJetScope(const AstJetScope&)=delete;
    AstJetScope& operator=(const AstJetScope&)=delete;
};
} // namespace kimi
