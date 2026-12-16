#include "../pack/kimi_pack_v6.h"
#include "../pack/kimi_shard_geometry.h"
#include "../src/target_root_decode.h"
#include "../comm/comm_decode_v5.cuh"
#include "kimi_kernels.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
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

    Rank(const pack::PackedDenseLayer& image, uint32_t world, uint32_t rank)
        : weights(image.bytes.size()), history(9u * width(world, rank)),
          kda(kStateWidth * kimi::shards::packed_attention_heads(world, rank)) {
        check(cudaMemcpy(weights.ptr, image.bytes.data(), image.bytes.size(), cudaMemcpyHostToDevice), "upload packed weights");
        history.clear();
        kda.clear();
        auto tensor = [&](const std::string& name, pack::PackV6Dtype dtype,
                          pack::PackV6Layout layout, uint32_t n, uint32_t k, size_t item_size) {
            const auto full_name = "L00." + name;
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
        if (image.meta.layer_idx != 0u || image.meta.is_mla || !image.meta.is_dense_ffn || image.meta.has_moe) {
            throw std::runtime_error("expected the initial KDA layer with a dense FFN");
        }
        layer.is_dense_ffn = true;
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
        linear("mlp_gate", dense, KIMI_HIDDEN, layer.w_dense_gate, layer.s_dense_gate);
        linear("mlp_up", dense, KIMI_HIDDEN, layer.w_dense_up, layer.s_dense_up);
        linear("mlp_down", KIMI_HIDDEN, dense, layer.w_dense_down, layer.s_dense_down);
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
        check(cudaMemcpy(upload, row.data(), sizeof(Hidden), cudaMemcpyHostToDevice), "upload layer input");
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

    explicit Mesh(const std::string& directory, uint32_t size, bool use_transport) : world(size) {
        for (uint32_t rank = 0; rank < size; ++rank) {
            const auto path = directory + "/rank" + std::to_string(rank) + ".kimi";
            pack::PackedDenseLayer image;
            std::string why;
            if ((rank == 0u && pack::read_pack_v6_dense_layer(path, world, rank, 0u, 4096u, image, why)) ||
                !pack::read_pack_v6_dense_layer(path, world, rank, 0u, 256u << 20u, image, why)) {
                throw std::runtime_error(path + ": " + why);
            }
            ranks.emplace_back(std::make_unique<Rank>(image, world, rank));
            if (ranks.back()->norm_hashes != ranks.front()->norm_hashes) {
                throw std::runtime_error(path + ": replicated layer norms disagree");
            }
        }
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

void compare(const char* label, uint32_t step, const Hidden& reference, const Hidden& candidate) {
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
    if (!std::isfinite(relative) || relative > 0.015 || max_abs > max_ref * 0.025) {
        throw std::runtime_error(std::string(label) + " exceeds BF16 reduction tolerances");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool use_transport = argc == 5 && std::strcmp(argv[4], "--sim-mesh") == 0;
    if (argc != 4 && !use_transport) {
        std::fprintf(stderr, "usage: %s TP6_PACK_DIR TP5_PACK_DIR EMBEDDING_ROWS_BF16 [--sim-mesh]\n", argv[0]);
        return 2;
    }
    try {
        Mesh tp6(argv[1], 6u, use_transport), tp5(argv[2], 5u, use_transport);
        if (tp6.ranks[0]->norm_hashes != tp5.ranks[0]->norm_hashes)
            throw std::runtime_error("TP5 and TP6 replicated layer norms disagree");
        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create compute stream");
        Scratch scratch(stream);
        std::ifstream embeddings(argv[3], std::ios::binary);
        if (!embeddings) throw std::runtime_error("unable to open token embeddings");
        uint32_t step = 0;
        if (use_transport) std::puts("Test production BF16 collectives on SimMesh and check each rank against the CPU oracle");
        Hidden input;
        while (embeddings.read(reinterpret_cast<char*>(input.data()), sizeof(input))) {
            const auto ref_attention = tp6.run(scratch, input, false);
            const auto ref_final = tp6.run(scratch, ref_attention, true);
            const auto actual_attention = tp5.run(scratch, input, false);
            const auto actual_final = tp5.run(scratch, actual_attention, true);
            const auto isolated_ffn = tp5.run(scratch, ref_attention, true);
            if (tp6.state_by_head() != tp5.state_by_head()) throw std::runtime_error("KDA recurrent state differs");
            compare("attention", step, ref_attention, actual_attention);
            compare("isolated FFN", step, ref_final, isolated_ffn);
            compare("complete layer", step, ref_final, actual_final);
            ++step;
        }
        if (step < 2u || embeddings.gcount() != 0) throw std::runtime_error("need at least two complete embedding rows");
        check(cudaStreamDestroy(stream), "destroy compute stream");
        std::printf("%u tokens passed layer 0 TP5 against TP6, with exact KDA state on all 96 heads\n", step);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
