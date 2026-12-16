#include "kimi_pack_v6.h"

#include <charconv>
#include <cstdio>
#include <string_view>

namespace {

bool parse_number(std::string_view text, uint32_t& number) {
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), number);
    return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size();
}

}  // namespace

int main(int argc, char** argv) {
    kimi_v6::PackV6Options options;
    if (argc != 5 || !parse_number(argv[1], options.world_size) || !parse_number(argv[2], options.rank)) {
        std::fprintf(stderr, "Usage: %s <world> <rank> <safetensors-dir> <output>\n", argv[0]);
        return 2;
    }

    options.num_layers = 1u;
    options.num_threads = 1u;
    options.pack_vocab = false;
    options.pack_moe = false;
    options.model_dir = argv[3];
    options.out_path = argv[4];
    options.verbose = false;
    return kimi_v6::pack_shard_v6(options) ? 0 : 1;
}
