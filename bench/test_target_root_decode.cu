#include "../pack/kimi_pack_v6.h"
#include "../pack/kimi_shard_geometry.h"
#include "../pack/kimi_routed_expert_shard.h"
#include "../src/target_root_decode.h"
#include "../src/tp5_moe_decode.h"
#include "../comm/comm_decode_v5.cuh"
#include "kimi_comm_v5_ext.h"
#include "kimi_kernels.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

namespace {

namespace pack = kimi_v6;
using Bf16 = __nv_bfloat16;
using Hidden = std::array<Bf16, KIMI_HIDDEN>;
constexpr uint32_t kStateWidth = KIMI_HEAD_DIM * KIMI_HEAD_DIM;

void check(cudaError_t status, const char* op) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}

template <typename T> class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) : count_(count) {
        check(cudaMalloc(&ptr, count * sizeof(T)), "allocate device buffer");
    }
    ~DeviceBuffer() { cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void clear() { check(cudaMemset(ptr, 0, count_ * sizeof(T)), "clear device buffer"); }
    T* ptr = nullptr;

private:
    size_t count_;
};

struct Rank {
    DeviceBuffer<uint8_t> weights;
    DeviceBuffer<Bf16> history;
    DeviceBuffer<float> kda;
    kimi::LoadedLayer layer;
    std::array<uint64_t, 6u> norm_hashes{};
    std::array<uint64_t, 2u> output_hashes{};

    Rank(const pack::PackedDenseLayer& image, uint32_t world, uint32_t rank)
        : weights(image.bytes.size()), history(9u * width(world, rank)),
          kda(kStateWidth * kimi::shards::packed_attention_heads(world, rank)) {
        check(cudaMemcpy(weights.ptr, image.bytes.data(), image.bytes.size(), cudaMemcpyHostToDevice), "upload packed weights");
        history.clear();
        kda.clear();
        const auto prefix = image.meta.layer_idx == 0u ? "L00." : "L01.";
        auto tensor = [&](const std::string& name, pack::PackV6Dtype dtype,
                          pack::PackV6Layout layout, uint32_t n, uint32_t k, size_t item_size) {
            const auto full_name = prefix + name;
            const auto it = std::find_if(image.tensors.begin(), image.tensors.end(),
                                         [&](const auto& t) { return full_name == t.name; });
            if (it == image.tensors.end() || it->dtype != dtype || it->layout != layout ||
                it->dims[0] != n || it->dims[1] != k || it->dims[2] != 0u || it->dims[3] != 0u ||
                it->byte_len != size_t(n) * std::max(k, 1u) * item_size) {
                throw std::runtime_error("unexpected descriptor for " + full_name);
            }
            return &*it;
        };
        auto bind = [&](const auto* t) { return weights.ptr + t->offset_in_section; };
        auto linear = [&](const char* base, uint32_t n, uint32_t k, uint8_t*& weight, uint8_t*& scale) {
            weight = bind(tensor(std::string(base) + ".w", pack::DTYPE_MXFP8_L1_W, pack::LAYOUT_L1_TILE_8X64, n, k, 1u));
            scale = bind(tensor(std::string(base) + ".s", pack::DTYPE_MXFP8_SCALE, pack::LAYOUT_ROW_MAJOR, n, k / 32u, 1u));
        };
        auto bf16 = [&](const char* name, uint32_t n, uint32_t k = 0u) {
            return reinterpret_cast<Bf16*>(bind(tensor(name, pack::DTYPE_BF16, pack::LAYOUT_ROW_MAJOR, n, k, 2u)));
        };
        auto norm = [&](const char* name, uint32_t slot) {
            const auto* t = tensor(name, pack::DTYPE_BF16, pack::LAYOUT_ROW_MAJOR, KIMI_HIDDEN, 0u, 2u);
            norm_hashes.at(slot) = t->xxh64;
            return reinterpret_cast<Bf16*>(bind(t));
        };
        if (image.meta.layer_idx > 1u || image.meta.is_mla || image.meta.has_moe ||
            bool(image.meta.is_dense_ffn) != (image.meta.layer_idx == 0u)) {
            throw std::runtime_error("expected KDA weights of layer 0 or the dense tensors of layer 1");
        }
        layer.is_dense_ffn = image.meta.is_dense_ffn;
        layer.input_ln = norm("input_ln", 0u);
        layer.post_attn_ln = norm("post_attn_ln", 1u);
        layer.attn_res_norm = norm("attn_res_norm", 2u);
        layer.attn_res_proj = norm("attn_res_proj", 3u);
        layer.mlp_res_norm = norm("mlp_res_norm", 4u);
        layer.mlp_res_proj = norm("mlp_res_proj", 5u);
        const uint32_t heads = kimi::shards::packed_attention_heads(world, rank);
        const uint32_t channels = width(world, rank);
        const uint32_t dense = kimi::shards::packed_dense_channels(world, rank);
        linear("qkvg", 4u * channels, KIMI_HIDDEN, layer.w_qkvg, layer.s_qkvg);
        linear("f_a", 128u, KIMI_HIDDEN, layer.w_fa, layer.s_fa);
        linear("f_b", channels, 128u, layer.w_fb, layer.s_fb);
        linear("b", heads, KIMI_HIDDEN, layer.w_b, layer.s_b);
        linear("o_proj", KIMI_HIDDEN, channels, layer.w_o, layer.s_o);
        output_hashes[0] = tensor("o_proj.w", pack::DTYPE_MXFP8_L1_W, pack::LAYOUT_L1_TILE_8X64,
                                  KIMI_HIDDEN, channels, 1u)->xxh64;
        output_hashes[1] = tensor("o_proj.s", pack::DTYPE_MXFP8_SCALE, pack::LAYOUT_ROW_MAJOR,
                                  KIMI_HIDDEN, channels / 32u, 1u)->xxh64;
        if (layer.is_dense_ffn) {
            linear("mlp_gate", dense, KIMI_HIDDEN, layer.w_dense_gate, layer.s_dense_gate);
            linear("mlp_up", dense, KIMI_HIDDEN, layer.w_dense_up, layer.s_dense_up);
            linear("mlp_down", KIMI_HIDDEN, dense, layer.w_dense_down, layer.s_dense_down);
        } else {
            const auto down = kimi::shards::routed_down_rows(world, rank);
            const auto up = kimi::shards::routed_up_rows(world, rank);
            const auto router = kimi::shards::router_rows(world, rank);
            if (down.first != image.meta.down_row0 || down.count != image.meta.down_rows ||
                up.first != image.meta.up_row0 || up.count != image.meta.up_rows ||
                router.first != image.meta.router_row0 || router.count != image.meta.router_rows) {
                throw std::runtime_error("routed tensor sharding differs from the pack manifest");
            }
            layer.down_count = down.count;
            layer.up_count = up.count;
            layer.router_offset = router.first;
            layer.router_count = router.count;
            linear("down_proj", down.count, KIMI_HIDDEN, layer.w_down_proj, layer.s_down_proj);
            linear("up_proj", up.count, KIMI_ROUTED_HIDDEN, layer.w_up_proj, layer.s_up_proj);
            layer.w_router = bf16("router_w", router.count, KIMI_HIDDEN);
            layer.router_bias = reinterpret_cast<float*>(bind(
                tensor("router_bias", pack::DTYPE_F32, pack::LAYOUT_ROW_MAJOR, router.count, 0u, 4u)));
            layer.routed_norm = bf16("routed_norm", KIMI_ROUTED_HIDDEN);
        }
        layer.conv_q = bf16("conv_q", channels, 4u);
        layer.conv_k = bf16("conv_k", channels, 4u);
        layer.conv_v = bf16("conv_v", channels, 4u);
        layer.o_norm = bf16("o_norm", KIMI_HEAD_DIM);
        layer.dt_bias = reinterpret_cast<float*>(bind(tensor("dt_bias", pack::DTYPE_F32, pack::LAYOUT_ROW_MAJOR, channels, 0u, 4u)));
        layer.a_log = reinterpret_cast<float*>(bind(tensor("a_log", pack::DTYPE_F32, pack::LAYOUT_ROW_MAJOR, heads, 0u, 4u)));
    }

    static uint32_t width(uint32_t world, uint32_t rank) {
        return kimi::shards::packed_attention_heads(world, rank) * KIMI_HEAD_DIM;
    }
};

struct Scratch {
    explicit Scratch(cudaStream_t s) : stream(s) {}

    static constexpr uint32_t attention = 24u * KIMI_HEAD_DIM;
    static constexpr uint32_t dense = kimi::shards::packed_dense_channels(5u, 0u);
    DeviceBuffer<Bf16> input{KIMI_HIDDEN}, prefix{KIMI_HIDDEN}, partial{KIMI_HIDDEN}, norm{KIMI_HIDDEN};
    DeviceBuffer<uint8_t> nq{KIMI_HIDDEN}, ns{KIMI_HIDDEN / 32u};
    DeviceBuffer<Bf16> qkvg{4u * attention}, fa{128u}, fb{attention}, beta{24u}, attn{attention};
    DeviceBuffer<uint8_t> aq{attention}, as{attention / 32u};
    DeviceBuffer<Bf16> gate{dense}, up{dense};
    DeviceBuffer<uint8_t> dq{dense}, ds{dense / 32u};
    cudaStream_t stream;

    void normalize(const Hidden& row, const kimi::LoadedLayer& layer, bool dense_stage) {
        auto* upload = dense_stage ? prefix.ptr : input.ptr;
        check(cudaMemcpyAsync(upload, row.data(), sizeof(Hidden), cudaMemcpyHostToDevice, stream),
              "upload layer input");
        kimi::AttnResPtrs banks{};
        banks.cands[0] = input.ptr;
        banks.cands[1] = prefix.ptr;
        banks.num_cands = dense_stage ? 2u : 1u;
        check(kimi::launch_attn_res_norm(banks, dense_stage ? layer.mlp_res_norm : layer.attn_res_norm,
                                        dense_stage ? layer.mlp_res_proj : layer.attn_res_proj,
                                        dense_stage ? layer.post_attn_ln : layer.input_ln,
                                        norm.ptr, nq.ptr, ns.ptr, nullptr, 1u, stream, kimi::AttnResImpl::Legacy),
              "normalize layer input");
    }

    Hidden download() {
        check(cudaStreamSynchronize(stream), "synchronize rank contribution");
        Hidden host;
        check(cudaMemcpy(host.data(), partial.ptr, sizeof(Hidden), cudaMemcpyDeviceToHost), "read rank contribution");
        return host;
    }
};

struct Mesh {
    struct Link {
        DeviceBuffer<Bf16> partial{KIMI_HIDDEN}, out{KIMI_HIDDEN};
        cudaStream_t stream{};
        Link() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create rank stream"); }
        ~Link() { cudaStreamDestroy(stream); }
    };

    explicit Mesh(const std::string& directory, uint32_t size, bool use_transport, uint32_t layer_idx = 0u) : world(size) {
        for (uint32_t rank = 0; rank < size; ++rank) {
            const auto path = directory + "/rank" + std::to_string(rank) + ".kimi";
            pack::PackedDenseLayer image;
            std::string why;
            if ((rank == 0u && pack::read_pack_v6_dense_layer(path, world, rank, layer_idx, 4096u, image, why)) ||
                !pack::read_pack_v6_dense_layer(path, world, rank, layer_idx, 256u << 20u, image, why)) {
                throw std::runtime_error(path + ": " + why);
            }
            ranks.emplace_back(std::make_unique<Rank>(image, world, rank));
            if (ranks.back()->norm_hashes != ranks.front()->norm_hashes) {
                throw std::runtime_error(path + ": replicated layer norms disagree");
            }
        }
        check(cudaDeviceSynchronize(), "complete rank weight and state initialization");
        if (use_transport) {
            CommV5SimMesh* sim = nullptr;
            if (kimi_comm_v5_sim_create(world, 256u * 1024u, 0, 22528, &sim) != COMM_V5_OK) {
                throw std::runtime_error("create SimMesh transport");
            }
            transport.reset(sim);
            for (uint32_t rank = 0u; rank < world; ++rank) links.emplace_back(std::make_unique<Link>());
        }
    }

    uint32_t world;
    std::vector<std::unique_ptr<Rank>> ranks;
    std::unique_ptr<CommV5SimMesh, decltype(&kimi_comm_v5_sim_destroy)> transport{
        nullptr, kimi_comm_v5_sim_destroy};
    std::vector<std::unique_ptr<Link>> links;
    std::array<std::vector<uint16_t>, 6u> kda_inputs;

    void capture_kda_inputs(const Scratch& scratch, uint32_t rank) {
        const auto heads = kimi::shards::attention_heads(world, rank);
        const uint32_t real = heads.count * KIMI_HEAD_DIM;
        const uint32_t padded = Rank::width(world, rank);
        for (auto& series : kda_inputs) series.resize(96u * KIMI_HEAD_DIM);
        for (uint32_t group = 0u; group < 4u; ++group) {
            check(cudaMemcpy(kda_inputs[group].data() + heads.first * KIMI_HEAD_DIM,
                             scratch.qkvg.ptr + group * padded, real * sizeof(uint16_t),
                             cudaMemcpyDeviceToHost), "read KDA projections");
        }
        check(cudaMemcpy(kda_inputs[4].data() + heads.first * KIMI_HEAD_DIM, scratch.fb.ptr,
                         real * sizeof(uint16_t), cudaMemcpyDeviceToHost), "read KDA decay projection");
        check(cudaMemcpy(kda_inputs[5].data() + heads.first, scratch.beta.ptr,
                         heads.count * sizeof(uint16_t), cudaMemcpyDeviceToHost), "read KDA beta projection");
    }

    Hidden run(Scratch& scratch, const Hidden& row, bool dense_stage) {
        scratch.normalize(row, ranks[0]->layer, dense_stage);
        std::vector<Hidden> values;
        for (uint32_t rank = 0u; rank < world; ++rank) {
            auto& d = *ranks[rank];
            if (dense_stage) {
                const kimi::RootDenseScratch temp{scratch.gate.ptr, scratch.up.ptr, scratch.dq.ptr, scratch.ds.ptr};
                check(kimi::launch_target_dense_root_partial(d.layer, world, rank, scratch.nq.ptr, scratch.ns.ptr,
                                                             temp, scratch.partial.ptr, scratch.stream),
                      "run dense FFN root projection");
            } else {
                const kimi::RootKdaScratch temp{scratch.qkvg.ptr, scratch.fa.ptr, scratch.fb.ptr, scratch.beta.ptr,
                                                scratch.attn.ptr, scratch.aq.ptr, scratch.as.ptr};
                check(kimi::launch_target_kda_root_partial(d.layer, world, rank, scratch.nq.ptr, scratch.ns.ptr,
                                                           d.history.ptr, d.kda.ptr, temp, scratch.partial.ptr,
                                                           scratch.stream), "run KDA root projection");
            }
            values.push_back(scratch.download());
            if (!dense_stage && !ranks[0]->layer.is_dense_ffn) {
                capture_kda_inputs(scratch, rank);
                for (uint32_t i = 0u; i < KIMI_HIDDEN; ++i) {
                    if (std::isfinite(float(values.back()[i]))) continue;
                    const auto width = Rank::width(world, rank);
                    std::vector<Bf16> activation(width);
                    std::vector<uint8_t> scales(width / 32u);
                    std::vector<uint8_t> codes(width);
                    check(cudaMemcpy(activation.data(), scratch.attn.ptr, width * sizeof(Bf16), cudaMemcpyDeviceToHost),
                          "read KDA activation");
                    check(cudaMemcpy(scales.data(), scratch.as.ptr, scales.size(), cudaMemcpyDeviceToHost),
                          "read KDA output scales");
                    check(cudaMemcpy(codes.data(), scratch.aq.ptr, codes.size(), cudaMemcpyDeviceToHost),
                          "read KDA output codes");
                    const auto bad_acts = std::count_if(activation.begin(), activation.end(),
                        [](Bf16 x) { return !std::isfinite(float(x)); });
                    const auto live = kimi::shards::attention_heads(world, rank).count * 4u;
                    const auto bad_scales = std::count(scales.begin(), scales.end(), uint8_t(255u));
                    const auto padded_bad = std::count_if(scales.begin() + live, scales.end(),
                        [](uint8_t scale) { return scale != 127u; });
                    const auto bad_codes = std::count_if(codes.begin(), codes.end(),
                        [](uint8_t code) { return (code & 0x7fu) == 0x7fu; });
                    std::fprintf(stderr, "TP%u rank %u attention output column %u non-finite. "
                                         "%td non-finite KDA activations, %td invalid codes, %td invalid scales, "
                                         "%td non-neutral pad scales\n",
                        world, rank, i, bad_acts, bad_codes, bad_scales, padded_bad);
                    for (size_t t = 0u; t < 2u; ++t) {
                        const auto* address = t == 0u ? d.layer.w_o : d.layer.s_o;
                        const size_t count = size_t(KIMI_HIDDEN) * (t == 0u ? width : width / 32u);
                        std::vector<uint8_t> weights(count);
                        check(cudaMemcpy(weights.data(), address, count, cudaMemcpyDeviceToHost), "read O projection weights");
                        const auto bad = std::count_if(weights.begin(), weights.end(), [t](uint8_t code) {
                            return t == 0u ? (code & 0x7fu) == 0x7fu : code == 255u;
                        });
                        std::fprintf(stderr, "TP%u rank %u O projection %s: checksum %s, %td invalid values\n",
                            world, rank, t == 0u ? "weights" : "scales",
                            pack::xxh64(weights.data(), count) == d.output_hashes[t] ? "matches" : "differs", bad);
                    }
                    throw std::runtime_error("non-finite attention contribution");
                }
            }
            if (transport) {
                auto& link = *links[rank];
                check(cudaMemcpy(link.partial.ptr, scratch.partial.ptr, sizeof(Hidden), cudaMemcpyDeviceToDevice),
                      "copy local contribution");
                if (dense_stage) {
                    check(cudaMemcpy(link.out.ptr, row.data(), sizeof(Hidden), cudaMemcpyHostToDevice),
                          "upload dense residual");
                }
            }
        }
        Hidden result;
        for (uint32_t i = 0u; i < KIMI_HIDDEN; ++i) {
            float value = 0.0f;
            for (const auto& partial : values) value += __bfloat162float(partial[i]);
            if (transport && dense_stage) value = __bfloat162float(__float2bfloat16_rn(value));
            result[i] = __float2bfloat16_rn(value + (dense_stage ? __bfloat162float(row[i]) : 0.0f));
        }
        if (transport) {
            check(cudaDeviceSynchronize(), "complete rank buffer copies");
            for (uint32_t rank = 0u; rank < world; ++rank) {
                const auto mem = kimi_comm_v5_sim_dev_mem(transport.get(), rank);
                const auto& link = *links[rank];
                if (dense_stage) {
                    kimi_comm_v5_ar_bf16_fused_add_residual(&mem, link.partial.ptr, link.out.ptr, KIMI_HIDDEN,
                        KIMI_HIDDEN, nullptr, COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u, link.stream);
                } else {
                    kimi_comm_v5_ar_bf16_fused(&mem, link.partial.ptr, link.out.ptr, KIMI_HIDDEN,
                        COMM_V5_SLOT_ATTN_AR, nullptr, 0u, link.stream);
                }
            }
            for (uint32_t rank = 0u; rank < world; ++rank) {
                Hidden actual;
                const auto& link = *links[rank];
                check(cudaStreamSynchronize(link.stream), "complete simulated rank reduction");
                if (kimi_comm_v5_sim_get_error(transport.get(), rank) != COMM_V5_OK) {
                    throw std::runtime_error("simulated transport failed");
                }
                check(cudaMemcpy(actual.data(), link.out.ptr, sizeof(Hidden), cudaMemcpyDeviceToHost),
                      "read rank output");
                if (std::memcmp(actual.data(), result.data(), sizeof(result)) != 0) {
                    throw std::runtime_error("rank output differs from the CPU BF16 reduction oracle");
                }
            }
        }
        return result;
    }

    Hidden run_attention_fp32(Scratch& scratch, const Hidden& row) {
        using FloatHidden = std::array<float, KIMI_HIDDEN>;
        struct AttentionBuffers {
            DeviceBuffer<float> local{KIMI_HIDDEN}, sum{KIMI_HIDDEN};
        };
        std::vector<std::unique_ptr<AttentionBuffers>> buffers;
        FloatHidden expected{};
        scratch.normalize(row, ranks[0]->layer, false);
        for (uint32_t r = 0u; r < world; ++r) {
            buffers.emplace_back(std::make_unique<AttentionBuffers>());
            const auto& d = *ranks[r];
            const kimi::RootKdaScratch temp{scratch.qkvg.ptr, scratch.fa.ptr, scratch.fb.ptr, scratch.beta.ptr,
                                            scratch.attn.ptr, scratch.aq.ptr, scratch.as.ptr};
            check(kimi::launch_target_kda_root_partial_fp32(d.layer, world, r, scratch.nq.ptr, scratch.ns.ptr,
                      d.history.ptr, d.kda.ptr, temp, buffers[r]->local.ptr, scratch.stream),
                  "run FP32 KDA root projection");
            check(cudaStreamSynchronize(scratch.stream), "complete FP32 attention projection");
            if (!d.layer.is_dense_ffn) capture_kda_inputs(scratch, r);
            FloatHidden contribution;
            check(cudaMemcpy(contribution.data(), buffers[r]->local.ptr, sizeof(contribution), cudaMemcpyDeviceToHost),
                  "read local FP32 attention projection");
            for (size_t i = 0; i < expected.size(); ++i) expected[i] += contribution[i];
        }
        for (uint32_t r = 0u; r < world; ++r) {
            const auto mem = kimi_comm_v5_sim_dev_mem(transport.get(), r);
            kimi_comm_v5_ar_f32_plain_fused(&mem, buffers[r]->local.ptr, buffers[r]->sum.ptr, KIMI_HIDDEN,
                COMM_V5_SLOT_ATTN_AR, nullptr, 0u, links[r]->stream);
        }
        Hidden rounded;
        for (uint32_t r = 0u; r < world; ++r) {
            check(cudaStreamSynchronize(links[r]->stream), "complete FP32 attention reduction");
            if (kimi_comm_v5_sim_get_error(transport.get(), r) != COMM_V5_OK) {
                throw std::runtime_error("simulated FP32 attention transport failed");
            }
            FloatHidden actual;
            check(cudaMemcpy(actual.data(), buffers[r]->sum.ptr, sizeof(actual), cudaMemcpyDeviceToHost), "read FP32 reduction");
            if (actual != expected) throw std::runtime_error("FP32 attention differs from the CPU rank sum");
            if (r == 0u) {
                for (size_t i = 0; i < actual.size(); ++i) rounded[i] = __float2bfloat16_rn(actual[i]);
            }
        }
        return rounded;
    }

    std::vector<float> state_by_head() const {
        std::vector<float> ordered(96u * kStateWidth);
        for (uint32_t rank = 0u; rank < world; ++rank) {
            const auto owners = kimi::shards::attention_heads(world, rank);
            check(cudaMemcpy(ordered.data() + owners.first * kStateWidth, ranks[rank]->kda.ptr,
                             owners.count * kStateWidth * sizeof(float), cudaMemcpyDeviceToHost), "read KDA state");
        }
        return ordered;
    }
};

void check_kda_state(const Mesh& tp6, const Mesh& tp5, uint32_t step) {
    const auto reference = tp6.state_by_head();
    const auto candidate = tp5.state_by_head();
    if (!std::all_of(reference.begin(), reference.end(), [](float x) { return std::isfinite(x); }) ||
        !std::all_of(candidate.begin(), candidate.end(), [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("KDA recurrent state is not finite");
    }
    if (std::memcmp(reference.data(), candidate.data(), reference.size() * sizeof(float)) == 0) return;
    size_t differences = 0, first = reference.size();
    double error_sq = 0.0, reference_sq = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < reference.size(); ++i) {
        const double a = reference[i], b = candidate[i];
        if (std::memcmp(&reference[i], &candidate[i], sizeof(float)) != 0) {
            ++differences;
            first = std::min(first, i);
        }
        const double error = std::abs(a - b);
        max_abs = std::max(max_abs, error);
        error_sq += error * error;
        reference_sq += a * a;
    }
    constexpr const char* names[] = {"q", "k", "v", "g", "decay", "beta"};
    for (size_t group = 0; group < tp6.kda_inputs.size(); ++group) {
        const auto& original = tp6.kda_inputs[group];
        const auto& current = tp5.kda_inputs[group];
        size_t bad = 0;
        for (size_t i = 0; i < original.size(); ++i) {
            if (original[i] == current[i]) continue;
            if (bad++ == 0u) {
                std::fprintf(stderr, "KDA %s first difference at %zu: %#x vs %#x\n",
                    names[group], i, original[i], current[i]);
            }
        }
        if (bad) std::fprintf(stderr, "KDA %s has %zu different words\n", names[group], bad);
    }
    std::fprintf(stderr, "step %u KDA state %zu/%zu values differ, relative L2 %.9g, max abs %.9g, "
                         "first at head %zu offset %zu: %.9g vs %.9g\n",
        step, differences, reference.size(), std::sqrt(error_sq / reference_sq), max_abs,
        first / kStateWidth, first % kStateWidth, reference[first], candidate[first]);
    throw std::runtime_error("KDA recurrent state differs");
}

template <typename Array>
Array read_device(const typename Array::value_type* source) {
    Array value;
    check(cudaMemcpy(value.data(), source, sizeof(value), cudaMemcpyDeviceToHost), "read simulated rank");
    return value;
}

std::vector<uint8_t> read_fixture(const std::string& path, size_t bytes) {
    std::ifstream input(path, std::ios::binary);
    std::vector<uint8_t> data(bytes);
    if (!input.read(reinterpret_cast<char*>(data.data()), bytes) ||
        input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("unexpected fixture size for " + path);
    }
    return data;
}

using Latent = std::array<Bf16, KIMI_ROUTED_HIDDEN>;
using Picks = std::array<uint32_t, KIMI_TOP_K>;
using Gates = std::array<float, KIMI_TOP_K>;

struct RoutedInput {
    Latent latent;
    Picks ids;
    Gates gates;
};

struct RoutedOutput {
    std::array<float, KIMI_ROUTED_HIDDEN> routed;
    std::array<float, KIMI_HIDDEN> shared;
    Hidden up, final;
    std::array<uint8_t, KIMI_ROUTED_HIDDEN> quant;
    std::array<uint8_t, KIMI_ROUTED_HIDDEN / 32u> scales;
};

struct RoutedRank {
    DeviceBuffer<Bf16> down{KIMI_ROUTED_HIDDEN}, latent{KIMI_ROUTED_HIDDEN}, up{KIMI_HIDDEN};
    DeviceBuffer<kimi::RouterCand> candidates{KIMI_TOP_K};
    DeviceBuffer<uint32_t> ids{KIMI_TOP_K};
    DeviceBuffer<float> gates{KIMI_TOP_K}, logits{KIMI_EXPERTS};
    DeviceBuffer<float> partial{KIMI_ROUTED_HIDDEN}, summed{KIMI_ROUTED_HIDDEN};
    DeviceBuffer<float> shared{KIMI_HIDDEN}, shared_owned{KIMI_HIDDEN};
    DeviceBuffer<uint8_t> quant{KIMI_ROUTED_HIDDEN}, scale{KIMI_ROUTED_HIDDEN / 32u};
    std::unique_ptr<DeviceBuffer<uint8_t>> shared_weights;
    size_t shared_bytes{};
};

struct ExpertFixture {
    std::array<int, KIMI_EXPERTS> slots;
    std::array<std::vector<uint8_t>, 6u> tp6;
    std::array<std::vector<uint8_t>, 5u> tp5;
    DeviceBuffer<uint8_t> device{KIMI_EXPERTS * kimi::shards::full_expert_layout(5u).record_bytes};
    DeviceBuffer<kimi::ActiveExpertGroup> groups{KIMI_TOP_K};
    DeviceBuffer<uint32_t> group_count{1u}, btab{KIMI_TOP_K * 4u * 512u};
    DeviceBuffer<float> partials{KIMI_TOP_K * KIMI_ROUTED_HIDDEN};
    DeviceBuffer<float> work{kimi::tp5_moe_workspace_floats(4u, 1u, 1u)};
    DeviceBuffer<uint8_t> shared_work{kimi::tp5_shared_k2_workspace_bytes(0u)};
    DeviceBuffer<uint32_t> shared_btab{8u * 512u};
    DeviceBuffer<float> shared_partials{kimi::KIMI_SHARED_K2_PART_FLOATS};

    explicit ExpertFixture(const std::string& directory) {
        slots.fill(-1);
        std::ifstream plan(directory + "/experts.txt");
        std::vector<uint32_t> experts;
        uint32_t id = 0u;
        while (plan >> id) {
            if (id >= KIMI_EXPERTS || (!experts.empty() && id <= experts.back())) {
                throw std::runtime_error("invalid expert plan");
            }
            slots[id] = experts.size();
            experts.push_back(id);
        }
        if (experts.empty() || !plan.eof()) throw std::runtime_error("missing or malformed expert plan");

        constexpr size_t source_stride = kimi::shards::full_expert_layout(4u).record_bytes;
        for (uint32_t r = 0u; r < tp6.size(); ++r) {
            tp6[r] = read_fixture(directory + "/experts-r" + std::to_string(r) + ".bin",
                                 experts.size() * source_stride);
        }
        for (size_t i = 0u; i < experts.size(); ++i) {
            std::vector<kimi::shards::ExpertRecord> source;
            for (const auto& rank : tp6) {
                source.emplace_back(rank.begin() + i * source_stride, rank.begin() + (i + 1u) * source_stride);
            }
            std::vector<kimi::shards::ExpertRecord> sharded;
            if (!kimi::shards::reshard_full_expert(source, 5u, sharded)) {
                throw std::runtime_error("TP6 ranks disagree on replicated expert scales");
            }
            for (uint32_t r = 0u; r < tp5.size(); ++r) {
                tp5[r].insert(tp5[r].end(), sharded[r].begin(), sharded[r].end());
            }
        }
    }

    size_t upload(uint32_t world, uint32_t rank, const Picks& ids, cudaStream_t stream) {
        const auto units = kimi::shards::routed_units(world, rank).count;
        const size_t stride = kimi::shards::full_expert_layout(units).record_bytes;
        const auto& records = world == 5u ? tp5[rank] : tp6[rank];
        for (const uint32_t expert : ids) {
            if (expert >= slots.size() || slots[expert] < 0) {
                throw std::runtime_error("GPU selected expert " + std::to_string(expert) +
                                         " absent from the transferred fixture");
            }
            check(cudaMemcpyAsync(device.ptr + expert * stride, records.data() + slots[expert] * stride,
                                  stride, cudaMemcpyHostToDevice, stream), "upload selected expert");
        }
        return KIMI_EXPERTS * stride;
    }
};

struct RoutedMesh {
    Mesh& mesh;
    std::vector<std::unique_ptr<RoutedRank>> buffers;

    explicit RoutedMesh(Mesh& inputs) : mesh(inputs) {
        for (uint32_t r = 0; r < mesh.world; ++r) buffers.emplace_back(std::make_unique<RoutedRank>());
    }

    void load_shared(const std::string& directory) {
        for (uint32_t r = 0; r < mesh.world; ++r) {
            auto& lane = *buffers[r];
            const uint32_t channels = kimi::shards::shared_channels(mesh.world, r).count;
            lane.shared_bytes = 3u * (size_t(channels / 128u) * 56u * 4096u + (KIMI_HIDDEN + channels) * 2u);
            const auto data = read_fixture(directory + "/tp" + std::to_string(mesh.world) +
                                           "/rank" + std::to_string(r) + ".bin", lane.shared_bytes);
            lane.shared_weights = std::make_unique<DeviceBuffer<uint8_t>>(data.size());
            check(cudaMemcpy(lane.shared_weights->ptr, data.data(), data.size(), cudaMemcpyHostToDevice),
                  "upload shared weights");
        }
        check(cudaDeviceSynchronize(), "complete shared weight uploads");
    }

    auto memory(uint32_t r) { return kimi_comm_v5_sim_dev_mem(mesh.transport.get(), r); }
    auto stream(uint32_t r) { return mesh.links[r]->stream; }

    void join(const char* stage) {
        for (uint32_t r = 0; r < mesh.world; ++r) {
            check(cudaStreamSynchronize(stream(r)), "synchronize MoE rank");
            const auto code = kimi_comm_v5_sim_get_error(mesh.transport.get(), r);
            if (code != COMM_V5_OK) {
                std::fprintf(stderr, "TP%u rank %u %s: collective status %d\n", mesh.world, r, stage, int(code));
                throw std::runtime_error("simulated MoE collective failed");
            }
        }
    }

    RoutedInput route(Scratch& scratch, const Hidden& residual) {
        scratch.normalize(residual, mesh.ranks[0]->layer, true);
        check(cudaStreamSynchronize(scratch.stream), "complete MoE normalization");
        const auto normalized = read_device<Hidden>(scratch.norm.ptr);
        for (size_t i = 0u; i < normalized.size(); ++i) {
            if (!std::isfinite(float(normalized[i]))) {
                std::fprintf(stderr, "TP%u MoE normalization: column %zu is %.9g, residual %.9g\n",
                             mesh.world, i, float(normalized[i]), float(residual[i]));
                throw std::runtime_error("non-finite MoE input");
            }
        }
        const auto desc = kimi::make_kimi_down_router_desc(mesh.world);
        for (uint32_t r = 0; r < mesh.world; ++r) {
            auto& lane = *buffers[r];
            const auto& layer = mesh.ranks[r]->layer;
            const auto st = stream(r);
            const kimi::Fp8Seg down{layer.w_down_proj, layer.s_down_proj, lane.down.ptr, layer.down_count};
            if (!kimi::launch_mxfp8_gemv_multi(scratch.nq.ptr, scratch.ns.ptr, &down, 1u,
                                              KIMI_HIDDEN, nullptr, 1u, nullptr, st)) {
                throw std::runtime_error("routed down projection failed");
            }
            kimi::launch_router_bf16_local_topk16(scratch.norm.ptr, layer.w_router, layer.router_bias,
                layer.router_offset, layer.router_count, lane.candidates.ptr, lane.logits.ptr, nullptr, 1u, st);
            const auto mem = memory(r);
            static_assert(sizeof(kimi::RouterCand) == sizeof(CommV5RouterCand));
            kimi_comm_v5_down_router_ag_fused(&mem, &desc, lane.down.ptr,
                reinterpret_cast<const CommV5RouterCand*>(lane.candidates.ptr), lane.latent.ptr,
                nullptr, nullptr, lane.gates.ptr, lane.ids.ptr, 1u, COMM_V5_SLOT_DOWN_ROUTER_AG, st);
        }
        join("down_proj and router");

        const auto& first = *buffers[0];
        const RoutedInput input{read_device<Latent>(first.latent.ptr), read_device<Picks>(first.ids.ptr),
                                read_device<Gates>(first.gates.ptr)};
        for (uint32_t r = 1u; r < mesh.world; ++r) {
            const auto& lane = *buffers[r];
            const auto latent = read_device<Latent>(lane.latent.ptr);
            if (std::memcmp(latent.data(), input.latent.data(), sizeof(latent)) != 0 ||
                read_device<Picks>(lane.ids.ptr) != input.ids || read_device<Gates>(lane.gates.ptr) != input.gates) {
                throw std::runtime_error("ranks disagree on latent or expert selection");
            }
        }
        return input;
    }

    void upload_selection(const Picks& ids, const Gates& gates) {
        for (uint32_t r = 0u; r < mesh.world; ++r) {
            const auto& lane = *buffers[r];
            const auto st = stream(r);
            check(cudaMemcpyAsync(lane.ids.ptr, ids.data(), sizeof(ids), cudaMemcpyHostToDevice, st),
                  "upload diagnostic expert order");
            check(cudaMemcpyAsync(lane.gates.ptr, gates.data(), sizeof(gates), cudaMemcpyHostToDevice, st),
                  "upload diagnostic expert gates");
        }
        join("upload diagnostic selection");
    }

    RoutedOutput run(Scratch& scratch, const Hidden& residual, const Picks& ids, ExpertFixture& fixture) {
        for (uint32_t r = 0; r < mesh.world; ++r) {
            auto& lane = *buffers[r];
            const auto st = stream(r);
            const auto bytes = fixture.upload(mesh.world, r, ids, st);
            if (mesh.world == 5u) {
                check(kimi::launch_tp5_moe_decode(lane.latent.ptr, lane.ids.ptr, lane.gates.ptr, fixture.device.ptr,
                    bytes, r, 1u, fixture.work.ptr, kimi::tp5_moe_workspace_floats(4u, 1u, 1u),
                    lane.partial.ptr, st, kimi::MoeLayout::Full, 1u), "run TP5 selected experts");
                check(kimi::launch_tp5_shared_k2_mlp(scratch.norm.ptr, lane.shared_weights->ptr, lane.shared_bytes,
                    r, 1u, fixture.shared_work.ptr, kimi::tp5_shared_k2_workspace_bytes(0u), lane.shared.ptr, st),
                    "run TP5 shared expert");
            } else {
                kimi::launch_moe_group_dispatch(lane.ids.ptr, lane.gates.ptr, fixture.groups.ptr,
                    fixture.group_count.ptr, nullptr, 1u, st);
                kimi::launch_moe_tp6_k1p5_fc1_fused(lane.latent.ptr, fixture.device.ptr, fixture.groups.ptr,
                    fixture.group_count.ptr, KIMI_TOP_K, fixture.btab.ptr, st);
                kimi::launch_moe_tp6_k1p5_down_quadob(fixture.btab.ptr, fixture.device.ptr, fixture.groups.ptr,
                    fixture.group_count.ptr, KIMI_TOP_K, lane.partial.ptr, st, fixture.partials.ptr, nullptr, 1u,
                    lane.ids.ptr);
                constexpr size_t codes = 8u * 56u * 4096u;
                const auto* shared = lane.shared_weights->ptr;
                kimi::launch_shared_k2_mlp(scratch.norm.ptr, shared, shared + codes, shared + 2u * codes,
                    reinterpret_cast<const __half*>(shared + 3u * codes), fixture.shared_btab.ptr,
                    lane.shared.ptr, nullptr, 1u, st, fixture.shared_partials.ptr);
            }
            check(cudaStreamSynchronize(st), "finish expert computation before reusing the workspace");
            check(cudaMemcpy(mesh.links[r]->out.ptr, residual.data(), sizeof(residual), cudaMemcpyHostToDevice),
                  "upload MoE residual");
        }
        check(cudaDeviceSynchronize(), "complete residual copies");
        for (uint32_t r = 0; r < mesh.world; ++r) {
            auto& lane = *buffers[r];
            const auto mem = memory(r);
            const auto st = stream(r);
            kimi_comm_v5_ar_f32_plain_fused(&mem, lane.partial.ptr, lane.summed.ptr, KIMI_ROUTED_HIDDEN,
                                             COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u, st);
        }
        join("routed reduction");
        for (uint32_t r = 0; r < mesh.world; ++r) {
            auto& lane = *buffers[r];
            const auto mem = memory(r);
            const auto st = stream(r);
            const auto& layer = mesh.ranks[r]->layer;
            kimi::launch_routed_norm_quant(lane.summed.ptr, layer.routed_norm, lane.quant.ptr, lane.scale.ptr,
                                            nullptr, 1u, st);
            const kimi::Fp8Seg up{layer.w_up_proj, layer.s_up_proj, lane.up.ptr, layer.up_count};
            if (!kimi::launch_mxfp8_gemv_multi(lane.quant.ptr, lane.scale.ptr, &up, 1u,
                                              KIMI_ROUTED_HIDDEN, nullptr, 1u, nullptr, st)) {
                throw std::runtime_error("routed up projection failed");
            }
            kimi_comm_v5_shared_col_reduce_f32(&mem, lane.shared.ptr, lane.shared_owned.ptr, 1u,
                                                COMM_V5_SLOT_AUX, st);
        }
        join("shared reduction and up_proj");
        for (uint32_t r = 0; r < mesh.world; ++r) {
            const auto& lane = *buffers[r];
            const auto mem = memory(r);
            const auto st = stream(r);
            const auto& layer = mesh.ranks[r]->layer;
            kimi::launch_comm_v5_up_allgather_add_residual_f32(mem, lane.up.ptr, layer.up_count,
                lane.shared_owned.ptr, mesh.links[r]->out.ptr, nullptr, 1u, COMM_V5_SLOT_UP_AG, st, 4);
        }
        join("output gather and residual");
        RoutedOutput output;
        const auto& first = *buffers[0];
        output.final = read_device<Hidden>(mesh.links[0]->out.ptr);
        output.routed = read_device<decltype(output.routed)>(first.summed.ptr);
        output.quant = read_device<decltype(output.quant)>(first.quant.ptr);
        output.scales = read_device<decltype(output.scales)>(first.scale.ptr);
        decltype(output.routed) reference_sum{};
        for (uint32_t r = 0u; r < mesh.world; ++r) {
            const auto& lane = *buffers[r];
            const auto cols = kimi::shards::routed_up_rows(mesh.world, r);
            check(cudaMemcpy(output.shared.data() + cols.first, lane.shared_owned.ptr, cols.count * sizeof(float),
                             cudaMemcpyDeviceToHost), "read shared reduction");
            check(cudaMemcpy(output.up.data() + cols.first, lane.up.ptr, cols.count * sizeof(Bf16),
                             cudaMemcpyDeviceToHost), "read up projection");
            const auto partial = read_device<decltype(output.routed)>(lane.partial.ptr);
            for (size_t i = 0; i < reference_sum.size(); ++i) reference_sum[i] += partial[i];
            const auto actual = read_device<Hidden>(mesh.links[r]->out.ptr);
            if (std::memcmp(actual.data(), output.final.data(), sizeof(output.final)) != 0) {
                throw std::runtime_error("ranks disagree on the MoE residual");
            }
        }
        if (reference_sum != output.routed) throw std::runtime_error("routed FP32 sum differs from the CPU oracle");
        for (uint32_t i = 0; i < KIMI_HIDDEN; ++i) {
            const auto expected = __float2bfloat16_rn(__bfloat162float(residual[i]) +
                __bfloat162float(output.up[i]) + output.shared[i]);
            if (__bfloat16_as_ushort(output.final[i]) != __bfloat16_as_ushort(expected)) {
                throw std::runtime_error("MoE residual differs from the CPU oracle");
            }
        }
        return output;
    }
};

void report_moe_deltas(const RoutedOutput& reference, const RoutedOutput& candidate) {
    auto measure = [](const char* label, const auto& a, const auto& b) {
        double base = 0.0, diff = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double x = float(a[i]), y = float(b[i]);
            base += x * x;
            diff += (x - y) * (x - y);
            max_abs = std::max(max_abs, std::abs(x - y));
        }
        const double relative = std::sqrt(diff / base);
        std::printf("isolated MoE %s: relative L2 %.7g, max abs %.7g\n", label, relative, max_abs);
        return relative;
    };
    const auto routed = measure("routed FP32 sum", reference.routed, candidate.routed);
    const auto shared = measure("shared FP32 sum", reference.shared, candidate.shared);
    if (!std::isfinite(routed) || !std::isfinite(shared) || routed > 2e-5 || shared > 2e-5) {
        throw std::runtime_error("isolated expert sums exceed FP32 tolerances");
    }
    measure("routed up projection", reference.up, candidate.up);
    const auto codes = std::inner_product(reference.quant.begin(), reference.quant.end(), candidate.quant.begin(),
        0u, std::plus<>(), std::not_equal_to<>());
    const auto scales = std::inner_product(reference.scales.begin(), reference.scales.end(), candidate.scales.begin(),
        0u, std::plus<>(), std::not_equal_to<>());
    std::printf("isolated MoE quantization differences: %u/%zu codes, %u/%zu scales\n",
                codes, reference.quant.size(), scales, reference.scales.size());
}

bool compare(const char* label, uint32_t step, const Hidden& reference, const Hidden& candidate) {
    double err2 = 0.0, ref2 = 0.0, max_abs = 0.0, max_ref = 0.0;
    for (uint32_t i = 0u; i < KIMI_HIDDEN; ++i) {
        const double a = __bfloat162float(reference[i]);
        const double b = __bfloat162float(candidate[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error(std::string(label) + " is not finite");
        err2 += (a - b) * (a - b);
        ref2 += a * a;
        max_abs = std::max(max_abs, std::abs(a - b));
        max_ref = std::max(max_ref, std::abs(a));
    }
    const double relative = std::sqrt(err2 / ref2);
    std::printf("step %u %s: relative L2 %.6g, max abs %.6g (max reference %.6g)\n",
                step, label, relative, max_abs, max_ref);
    const bool pass = std::isfinite(relative) && relative <= 0.015 && max_abs <= max_ref * 0.025;
    if (!pass) std::fprintf(stderr, "step %u %s exceeds BF16 reduction tolerances\n", step, label);
    return pass;
}

}  // namespace

int main(int argc, char** argv) {
    const bool fp32_attention = argc > 4 && std::strcmp(argv[argc - 1], "--fp32-attention") == 0;
    const int mode_argc = argc - int(fp32_attention);
    const bool plan = mode_argc == 6 && std::strcmp(argv[4], "--route-plan") == 0;
    const bool routed = mode_argc == 6 && std::strcmp(argv[4], "--routed-layer") == 0;
    const bool use_transport = routed || plan || (mode_argc == 5 && std::strcmp(argv[4], "--sim-mesh") == 0);
    if ((mode_argc != 4 || fp32_attention) && !use_transport) {
        std::fprintf(stderr, "usage: %s TP6_PACK_DIR TP5_PACK_DIR EMBEDDING_ROWS_BF16 "
                             "[--sim-mesh | --route-plan FILE | --routed-layer FIXTURE_DIR] [--fp32-attention]\n", argv[0]);
        return 2;
    }
    try {
        const uint32_t layer_idx = plan || routed ? 1u : 0u;
        Mesh tp6(argv[1], 6u, use_transport, layer_idx), tp5(argv[2], 5u, use_transport, layer_idx);
        if (tp6.ranks[0]->norm_hashes != tp5.ranks[0]->norm_hashes)
            throw std::runtime_error("TP5 and TP6 replicated layer norms disagree");
        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create compute stream");
        Scratch scratch(stream);
        std::unique_ptr<RoutedMesh> moe6, moe5;
        std::unique_ptr<ExpertFixture> fixture;
        if (layer_idx == 1u) {
            moe6 = std::make_unique<RoutedMesh>(tp6);
            moe5 = std::make_unique<RoutedMesh>(tp5);
        }
        if (routed) {
            fixture = std::make_unique<ExpertFixture>(argv[5]);
            moe6->load_shared(argv[5]);
            moe5->load_shared(argv[5]);
        }
        std::ifstream embeddings(argv[3], std::ios::binary);
        if (!embeddings) throw std::runtime_error("unable to open token embeddings");
        uint32_t step = 0;
        if (use_transport) std::puts("Test production BF16 collectives on SimMesh and check each rank against the CPU oracle");
        if (fp32_attention) std::puts("TP5 attention projection and transport use FP32, rounded after rank reduction");
        std::set<uint32_t> selected;
        bool numerical_pass = true;
        Hidden input;
        while (embeddings.read(reinterpret_cast<char*>(input.data()), sizeof(input))) {
            const auto ref_attention = tp6.run(scratch, input, false);
            const auto actual_attention = fp32_attention ? tp5.run_attention_fp32(scratch, input)
                                                        : tp5.run(scratch, input, false);
            check_kda_state(tp6, tp5, step);
            if (routed) numerical_pass &= compare("attention", step, ref_attention, actual_attention);
            if (layer_idx == 0u) {
                const auto ref_final = tp6.run(scratch, ref_attention, true);
                const auto actual_final = tp5.run(scratch, actual_attention, true);
                const auto isolated_ffn = tp5.run(scratch, ref_attention, true);
                numerical_pass &= compare("attention", step, ref_attention, actual_attention);
                numerical_pass &= compare("isolated FFN", step, ref_final, isolated_ffn);
                numerical_pass &= compare("complete layer", step, ref_final, actual_final);
            } else {
                const auto route6 = moe6->route(scratch, ref_attention);
                std::printf("step %u TP6 top-16:", step);
                for (uint32_t id : route6.ids) std::printf(" %u", id);
                std::putchar('\n');
                RoutedOutput ref_final{};
                if (routed) ref_final = moe6->run(scratch, ref_attention, route6.ids, *fixture);
                const auto isolated = moe5->route(scratch, ref_attention);
                if (isolated.ids != route6.ids || isolated.gates != route6.gates ||
                    std::memcmp(isolated.latent.data(), route6.latent.data(), sizeof(isolated.latent)) != 0) {
                    throw std::runtime_error("TP5 router or down_proj differs from TP6 on identical input");
                }
                RoutedOutput isolated_final{};
                if (routed) isolated_final = moe5->run(scratch, ref_attention, isolated.ids, *fixture);
                const auto route5 = moe5->route(scratch, actual_attention);
                std::printf("step %u TP5 top-16:", step);
                for (uint32_t id : route5.ids) std::printf(" %u", id);
                std::putchar('\n');
                selected.insert(route6.ids.begin(), route6.ids.end());
                selected.insert(route5.ids.begin(), route5.ids.end());
                if (routed) {
                    const auto actual_final = moe5->run(scratch, actual_attention, route5.ids, *fixture);
                    std::printf("step %u full-layer expert IDs %s in order\n",
                        step, route6.ids == route5.ids ? "match" : "differ");
                    report_moe_deltas(ref_final, isolated_final);
                    numerical_pass &= compare("isolated routed FFN", step, ref_final.final, isolated_final.final);
                    const bool full_pass = compare("complete routed layer", step, ref_final.final, actual_final.final);
                    numerical_pass &= full_pass;
                    if (!full_pass && std::is_permutation(route5.ids.begin(), route5.ids.end(), route6.ids.begin())) {
                        Gates reordered{};
                        for (size_t i = 0u; i < route6.ids.size(); ++i) {
                            const auto it = std::find(route5.ids.begin(), route5.ids.end(), route6.ids[i]);
                            reordered[i] = route5.gates[it - route5.ids.begin()];
                        }
                        moe5->upload_selection(route6.ids, reordered);
                        const auto order_only = moe5->run(scratch, actual_attention, route6.ids, *fixture);
                        compare("diagnostic TP6 expert order", step, ref_final.final, order_only.final);
                        moe5->upload_selection(route6.ids, route6.gates);
                        const auto reference_gates = moe5->run(scratch, actual_attention, route6.ids, *fixture);
                        compare("diagnostic TP6 expert order and gates", step, ref_final.final, reference_gates.final);
                    }
                }
            }
            ++step;
        }
        if (step < 2u || embeddings.gcount() != 0) throw std::runtime_error("need at least two complete embedding rows");
        check(cudaStreamDestroy(stream), "destroy compute stream");
        if (plan) {
            std::ofstream out(argv[5]);
            for (const uint32_t expert : selected) out << expert << '\n';
            out.close();
            if (!out) throw std::runtime_error("failed to write verified expert plan");
            std::printf("%u tokens selected %zu distinct experts with an exact TP5 router on the same input\n",
                        step, selected.size());
        } else {
            std::printf("%u tokens checked layer %u TP5 against TP6, with exact KDA state on all 96 heads. "
                        "Layer tolerance %s.\n", step, layer_idx, numerical_pass ? "passed" : "failed");
            if (!numerical_pass) return 1;
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
