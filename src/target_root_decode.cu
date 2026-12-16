#include "target_root_decode.h"

#include "kimi_kernels.cuh"
#include "../pack/kimi_shard_geometry.h"

namespace kimi {

cudaError_t launch_target_kda_root_partial(
    const LoadedLayer& layer, uint32_t world, uint32_t rank,
    const uint8_t* norm_fp8, const uint8_t* norm_scale,
    __nv_bfloat16* conv_history, float* state,
    const RootKdaScratch& scratch, __nv_bfloat16* partial, cudaStream_t stream)
{
    if ((world != 5u && world != 6u) || rank >= world || layer.is_mla) return cudaErrorInvalidValue;
    const uint32_t heads = shards::packed_attention_heads(world, rank);
    const uint32_t width = heads * KIMI_HEAD_DIM;
    if (!layer.w_qkvg || !layer.s_qkvg || !conv_history || !state ||
        !scratch.qkvg || !scratch.fa || !scratch.fb || !scratch.beta || !scratch.output_scale) {
        return cudaErrorInvalidValue;
    }

    Fp8Seg inputs[6] = {};
    for (uint32_t group = 0u; group < 4u; ++group) {
        const size_t row = size_t(group) * width;
        inputs[group] = {layer.w_qkvg + row * KIMI_HIDDEN,
                         layer.s_qkvg + row * (KIMI_HIDDEN / 32u),
                         scratch.qkvg + row, width};
    }
    inputs[4] = {layer.w_fa, layer.s_fa, scratch.fa, 128u};
    inputs[5] = {layer.w_b, layer.s_b, scratch.beta, heads};
    if (!launch_mxfp8_gemv_multi(norm_fp8, norm_scale, inputs, 6u, KIMI_HIDDEN, nullptr, 1u, nullptr, stream) ||
        !launch_mxfp8_gemv_bf16_in_k128(scratch.fa, layer.w_fb, layer.s_fb, scratch.fb, width, nullptr, 1u, stream)) {
        return cudaErrorInvalidValue;
    }

    const auto* q = scratch.qkvg;
    const auto* k = q + width;
    const auto* v = k + width;
    const auto* g = v + width;
    auto* hist_q = conv_history;
    auto* hist_k = hist_q + 3u * width;
    auto* hist_v = hist_k + 3u * width;
    if (world == 5u) {
        const auto status = launch_kda_fused_root_tp5(
            q, k, v, g, scratch.fb, scratch.beta, layer.conv_q, layer.conv_k, layer.conv_v,
            layer.dt_bias, layer.a_log, layer.o_norm, hist_q, hist_k, hist_v,
            state, scratch.output, scratch.output_fp8, scratch.output_scale, rank, stream);
        if (status != cudaSuccess) return status;
    } else {
        launch_kda_fused_decode(q, k, v, g, scratch.fb, scratch.beta, layer.conv_q, layer.conv_k, layer.conv_v,
                                layer.dt_bias, layer.a_log, layer.o_norm, hist_q, hist_k, hist_v, state, nullptr,
                                scratch.output, scratch.output_fp8, scratch.output_scale, nullptr, 1u, stream);
        if (const auto status = cudaPeekAtLastError(); status != cudaSuccess) return status;
    }

    const Fp8Seg projection{layer.w_o, layer.s_o, partial, KIMI_HIDDEN};
    return launch_mxfp8_gemv_multi(scratch.output_fp8, scratch.output_scale, &projection,
                                  1u, width, nullptr, 1u, nullptr, stream) ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t launch_target_dense_root_partial(
    const LoadedLayer& layer, uint32_t world, uint32_t rank,
    const uint8_t* norm_fp8, const uint8_t* norm_scale,
    const RootDenseScratch& scratch, __nv_bfloat16* partial, cudaStream_t stream)
{
    if ((world != 5u && world != 6u) || rank >= world || !layer.is_dense_ffn ||
        !scratch.hidden_fp8 || !scratch.hidden_scale) {
        return cudaErrorInvalidValue;
    }
    const uint32_t width = shards::packed_dense_channels(world, rank);
    const Fp8Seg input[] = {{layer.w_dense_gate, layer.s_dense_gate, scratch.gate, width},
                            {layer.w_dense_up, layer.s_dense_up, scratch.up, width}};
    if (!launch_mxfp8_gemv_multi(norm_fp8, norm_scale, input, 2u, KIMI_HIDDEN, nullptr, 1u, nullptr, stream)) {
        return cudaErrorInvalidValue;
    }
    launch_situ_quant(scratch.gate, scratch.up, scratch.hidden_fp8, scratch.hidden_scale, width, nullptr, 1u, stream);
    if (const auto status = cudaPeekAtLastError(); status != cudaSuccess) return status;
    const Fp8Seg output{layer.w_dense_down, layer.s_dense_down, partial, KIMI_HIDDEN};
    return launch_mxfp8_gemv_multi(scratch.hidden_fp8, scratch.hidden_scale, &output,
                                  1u, width, nullptr, 1u, nullptr, stream) ? cudaSuccess : cudaErrorInvalidValue;
}

}  // namespace kimi
