#include "kimi_comm_v5.h"
#include "../pack/kimi_shard_geometry.h"

#include <arpa/inet.h>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr uint32_t ranks = 5u;
constexpr uint32_t width = 7168u;

bool parse_integer(std::string_view text, uint32_t& number) {
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), number);
    return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size();
}

bool valid_peers(std::string_view list) {
    std::set<std::string> seen;
    for (size_t begin = 0u; begin <= list.size();) {
        const size_t comma = list.find(',', begin);
        const auto peer = list.substr(begin, comma == std::string_view::npos ? comma : comma - begin);
        const auto colon = peer.find(':');
        if (colon == std::string_view::npos) return false;
        const std::string ipv4(peer.substr(0u, colon));
        in_addr address{};
        uint32_t port = 0u;
        if (inet_pton(AF_INET, ipv4.c_str(), &address) != 1 ||
            !parse_integer(peer.substr(colon + 1u), port) || port == 0u || port > 65535u ||
            !seen.insert(ipv4).second) return false;
        if (comma == std::string_view::npos) break;
        begin = comma + 1u;
    }
    return seen.size() == ranks;
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
}

struct DeviceFree {
    void operator()(void* pointer) const { cudaFree(pointer); }
};

template <typename T>
std::unique_ptr<T, DeviceFree> allocate(size_t count) {
    T* buffer = nullptr;
    check_cuda(cudaMalloc(&buffer, count * sizeof(T)), "cudaMalloc");
    return std::unique_ptr<T, DeviceFree>(buffer);
}

bool check_ragged_router(const CommV5DevMem& memory) {
    constexpr uint32_t top_k = 16u;
    constexpr uint32_t total_columns = 3584u;
    CommV5DownRouterDesc descriptor{};
    descriptor.top_k = top_k;
    descriptor.route_scale = 1.0f;
    descriptor.total_down_cols = total_columns;
    for (uint32_t rank = 0u; rank < ranks; ++rank) {
        const auto range = kimi::shards::routed_down_rows(ranks, rank);
        descriptor.down_cols[rank] = range.count;
        descriptor.down_offs[rank] = range.first;
    }

    const uint32_t local_columns = descriptor.down_cols[memory.rank];
    std::vector<comm_v5_bf16_t> columns(local_columns);
    for (uint32_t col = 0u; col < local_columns; ++col) {
        columns[col] = __float2bfloat16(float((descriptor.down_offs[memory.rank] + col) % 127u));
    }
    std::vector<CommV5RouterCand> candidates(top_k);
    const auto router = kimi::shards::router_rows(ranks, memory.rank);
    for (uint32_t pick = 0u; pick < top_k; ++pick) {
        const uint32_t id = router.first + router.count - 1u - pick;
        candidates[pick] = {float(id), 1.0f, id};
    }

    auto input = allocate<comm_v5_bf16_t>(local_columns);
    auto out = allocate<comm_v5_bf16_t>(total_columns);
    auto input_cands = allocate<CommV5RouterCand>(top_k);
    auto output_ids = allocate<uint32_t>(top_k);
    auto output_gates = allocate<float>(top_k);
    check_cuda(cudaMemcpy(input.get(), columns.data(), local_columns * sizeof(columns[0]), cudaMemcpyHostToDevice), "columns copy");
    check_cuda(cudaMemcpy(input_cands.get(), candidates.data(), top_k * sizeof(candidates[0]), cudaMemcpyHostToDevice), "router copy");
    kimi_comm_v5_allgather_down_router_send(&memory, &descriptor, input.get(), input_cands.get(), 1u,
                                           COMM_V5_SLOT_DOWN_ROUTER_AG, nullptr);
    kimi_comm_v5_allgather_down_router_wait(&memory, &descriptor, out.get(), nullptr, nullptr, output_gates.get(),
                                           output_ids.get(), 1u, COMM_V5_SLOT_DOWN_ROUTER_AG, nullptr);
    check_cuda(cudaDeviceSynchronize(), "ragged router all-gather");

    std::vector<comm_v5_bf16_t> gathered(total_columns);
    std::vector<uint32_t> ids(top_k);
    std::vector<float> gates(top_k);
    check_cuda(cudaMemcpy(gathered.data(), out.get(), total_columns * sizeof(gathered[0]), cudaMemcpyDeviceToHost), "gather copy");
    check_cuda(cudaMemcpy(ids.data(), output_ids.get(), top_k * sizeof(ids[0]), cudaMemcpyDeviceToHost), "ids copy");
    check_cuda(cudaMemcpy(gates.data(), output_gates.get(), top_k * sizeof(gates[0]), cudaMemcpyDeviceToHost), "gates copy");
    for (uint32_t col = 0u; col < total_columns; ++col) {
        if (__bfloat162float(gathered[col]) != float(col % 127u)) return false;
    }
    for (uint32_t pick = 0u; pick < top_k; ++pick) {
        if (ids[pick] != 895u - pick || gates[pick] != 1.0f / float(top_k)) return false;
    }
    return true;
}

int run(const CommV5Config& config) {
    auto input = allocate<float>(width);
    auto output = allocate<float>(width);
    std::vector<float> values(width);
    for (uint32_t i = 0u; i < width; ++i) values[i] = float((config.rank + 1u) * 16u + i % 17u);
    check_cuda(cudaMemcpy(input.get(), values.data(), width * sizeof(float), cudaMemcpyHostToDevice), "input copy");

    CommV5Handle* handle = nullptr;
    const auto status = kimi_comm_v5_init(&config, &handle);
    if (status != COMM_V5_OK || !handle) {
        std::fprintf(stderr, "rank %u collective init failed: %d\n", config.rank, int(status));
        return 1;
    }
    std::unique_ptr<CommV5Handle, decltype(&kimi_comm_v5_shutdown)> session(handle, kimi_comm_v5_shutdown);
    const auto memory = kimi_comm_v5_dev_mem(handle);
    kimi_comm_v5_ar_send_f32(&memory, input.get(), width, 0u, nullptr);
    kimi_comm_v5_ar_wait_f32(&memory, output.get(), width, 0u, nullptr, 0u, nullptr);
    check_cuda(cudaDeviceSynchronize(), "FP32 all-reduce");
    if (kimi_comm_v5_get_error(handle) != COMM_V5_OK) {
        std::fprintf(stderr, "rank %u reported a collective transport error\n", config.rank);
        return 1;
    }
    check_cuda(cudaMemcpy(values.data(), output.get(), width * sizeof(float), cudaMemcpyDeviceToHost), "output copy");
    for (uint32_t i = 0u; i < width; ++i) {
        const float expected = float(240u + ranks * (i % 17u));
        if (values[i] != expected) {
            std::fprintf(stderr, "rank %u element %u: got %.9g, expected %.9g\n", config.rank, i, values[i], expected);
            return 1;
        }
    }
    if (!check_ragged_router(memory) || kimi_comm_v5_get_error(handle) != COMM_V5_OK) {
        std::fprintf(stderr, "rank %u failed the ragged router all-gather\n", config.rank);
        return 1;
    }
    std::printf("rank %u: %u exact FP32 values, ragged columns and top-16 exact across %u ranks\n",
                config.rank, width, ranks);
    // Keep every rank alive until all peers have read and checked their receive buffers.
    const uint8_t pass = 1u;
    uint8_t mesh_pass = 0u;
    return kimi_comm_v5_ctrl_allreduce_and_bytes(handle, &pass, &mesh_pass, 1u) && mesh_pass == pass ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const auto mode = argc > 1 ? std::string_view(argv[1]) : std::string_view{};
    uint32_t rank = 0u, gid0 = 0u, gid1 = 0u;
    if (argc != 8 || (mode != "--dry-run" && mode != "--run") ||
        !parse_integer(argv[2], rank) || rank >= ranks || !valid_peers(argv[3]) ||
        !*argv[4] || !parse_integer(argv[5], gid0) || gid0 > 255u ||
        !*argv[6] || !parse_integer(argv[7], gid1) || gid1 > 255u) {
        std::fprintf(stderr, "Usage: %s --dry-run|--run rank five-ipv4:port-peers dev0 gid0 dev1 gid1\n", argv[0]);
        return 2;
    }
    if (mode == "--dry-run") {
        std::printf("rank %u of %u: peers and dual-rail arguments valid\n", rank, ranks);
        return 0;
    }

    CommV5Config config{};
    config.rank = rank;
    config.world_size = ranks;
    config.peers_csv = argv[3];
    config.dev0 = argv[4];
    config.gid_idx = static_cast<int>(gid0);
    config.dev1 = argv[6];
    config.gid_idx1 = static_cast<int>(gid1);
    config.gid_idx1_set = 1u;
    config.proxy_cores[0] = config.proxy_cores[1] = -1;
    return run(config);
}
