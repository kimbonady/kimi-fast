#include "kimi_pack_v6.h"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) return 2;
    std::vector<uint8_t> bytes{0xA5};
    std::string why;
    auto read = [&](uint32_t rank, uint32_t layer) {
        return kimi_v6::read_tp5_full_moe_layer(argv[1], rank, layer, bytes, why);
    };
    if (argc == 3) {
        assert(!read(4u, 1u) && why == argv[2]);
        assert(bytes.size() == 1u && bytes[0] == 0xA5);
        std::printf("Refused %s and preserved previous output\n", why.c_str());
        return 0;
    }

    assert(!read(3u, 1u) && why == "TP5 pack identity or layer range mismatch");
    assert(!read(4u, 3u) && why == "TP5 pack identity or layer range mismatch");
    assert(!read(5u, 1u) && why == "invalid rank or routed layer for TP5");
    assert(bytes.size() == 1u && bytes[0] == 0xA5);
    assert(read(4u, 1u) && why.empty());
    constexpr size_t stride = 1315584;
    assert(bytes.size() == 896u * stride && bytes[895u * stride + 6u * 3072u] == 11u);
    std::puts("Read all 896 full expert records from experimental TP5 rank 4, layer 1");
}
