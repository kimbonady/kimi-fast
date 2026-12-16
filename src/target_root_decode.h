#pragma once

#include "kimi_loader.h"

namespace kimi {

// Scratch owned by the caller for one target token. The widths are the local
// packed head count times KIMI_HEAD_DIM and the local packed dense FFN width.
struct RootKdaScratch {
    __nv_bfloat16* qkvg;       // four attention-width vectors
    __nv_bfloat16* fa;         // 128
    __nv_bfloat16* fb;         // attention width
    __nv_bfloat16* beta;       // packed head count
    __nv_bfloat16* output;     // attention width
    uint8_t* output_fp8;       // attention width
    uint8_t* output_scale;     // attention width / 32
};

struct RootDenseScratch {
    __nv_bfloat16* gate;
    __nv_bfloat16* up;
    uint8_t* hidden_fp8;
    uint8_t* hidden_scale;
};

// Rank-local attention projection consumed by the ordinary BF16 all-reduce.
// The KDA convolution history and recurrent state advance in place.
cudaError_t launch_target_kda_root_partial(
    const LoadedLayer& layer, uint32_t world, uint32_t rank,
    const uint8_t* norm_fp8, const uint8_t* norm_scale,
    __nv_bfloat16* conv_history, float* state,
    const RootKdaScratch& scratch, __nv_bfloat16* partial, cudaStream_t stream);

cudaError_t launch_target_dense_root_partial(
    const LoadedLayer& layer, uint32_t world, uint32_t rank,
    const uint8_t* norm_fp8, const uint8_t* norm_scale,
    const RootDenseScratch& scratch, __nv_bfloat16* partial, cudaStream_t stream);

}  // namespace kimi
