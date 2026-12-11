// test_policy_host.cpp — host checks of the run-time policy parameters (src/kimi_policy.h, KIMI_POLICY_FILE):
//   1. defaults: every knob equals today's compiled constant; an empty file, a file of comments and the boot echo
//      parse back to the same record bytes and hash (the hash is pinned);
//   2. parsing: every key, every error class (unknown / repeated key, malformed or out-of-range value, the cross-field
//      rules, the reserved wide-copy section) and a mismatch report that names the differing knobs;
//   3. hashing: changing any single knob changes the record and the hash;
//   4. decisions: the horizon built from the default parameters takes the same decision as the compiled policy on
//      every case of the spec_horizon corpus (and gives its golden fingerprint), a file's cost pair acts exactly like
//      spec_horizon_policy_for_cost, and the adaptive dynamic K level follows the constant form step by step.
// Build: make build/host/test_policy (always with -DKIMI_POLICY_FILE=1; see the Makefile).
#include "../src/kimi_policy.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#if !KIMI_POLICY_FILE
#error "test_policy_host needs -DKIMI_POLICY_FILE=1"
#endif

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("  [FAIL] %s:%d: ", __FILE__, __LINE__);           \
            std::printf(__VA_ARGS__);                                      \
            std::printf("\n");                                             \
            g_fail++;                                                      \
        }                                                                  \
    } while (0)

using namespace kimi;
using policy::PolicyParams;

bool same_bytes(const PolicyParams& a, const PolicyParams& b) {
    const auto ra = policy::make_record(a), rb = policy::make_record(b);
    return std::memcmp(&ra, &rb, sizeof(ra)) == 0;
}

PolicyParams parse_ok(const std::string& text) {
    PolicyParams p{};
    std::string err;
    const bool ok = policy::parse(text, p, &err);
    CHECK(ok, "parse failed: %s\n--- text ---\n%s", err.c_str(), text.c_str());
    return p;
}

std::string parse_err(const std::string& text) {
    PolicyParams p{};
    std::string err;
    const bool ok = policy::parse(text, p, &err);
    CHECK(!ok, "accepted invalid text:\n%s", text.c_str());
    return err;
}

std::string echo_text(const PolicyParams& p) {
    char* buf = nullptr;
    size_t len = 0;
    FILE* f = open_memstream(&buf, &len);
    policy::echo(f, "[r0]", p, "test");
    std::fclose(f);
    // Turn "[r0]   key=value" lines into a policy file; the header and hash lines become comments.
    std::string out, all(buf, len);
    std::free(buf);
    size_t pos = 0;
    while (pos < all.size()) {
        size_t end = all.find('\n', pos);
        if (end == std::string::npos) end = all.size();
        std::string line = all.substr(pos, end - pos);
        pos = end + 1;
        const size_t key = line.find_first_not_of(' ', 4);
        if (line.find(" policy ") != std::string::npos) out += "# " + line + "\n";
        else out += line.substr(key) + "\n";
    }
    return out;
}

void test_defaults() {
    std::printf("[TEST] policy: defaults are the compiled constants, empty / comment / echoed files keep them\n");
    const PolicyParams d{};
    const auto& h = d.horizon;
    const spec_boost::SpecHorizonPolicy sp{};
    CHECK(h.step_ms == spec_boost::kHorizonStepMs && h.row_ms == spec_boost::kHorizonRowMs &&
              h.turbo_step_ms == spec_boost::kHorizonTurboStepMs && h.turbo_row_ms == spec_boost::kHorizonTurboRowMs,
          "horizon cost pairs differ from KIMI_HORIZON_*");
    CHECK(h.default_rows == sp.default_rows && h.low_conf_rows == sp.low_conf_rows && h.min_rows == sp.min_rows &&
              h.max_rows == sp.max_rows && h.low_conf == 0.35f && h.deep_conf == 0.80f,
          "horizon rows / gates differ from SpecHorizonPolicy{} and the engine's 0.35 / 0.80");
    CHECK(h.exit_ref_p == 0.12f && h.entry_ref_p == 0.35f && h.floor_ref_p == 0.22f, "reference survival gates");
    CHECK(d.dynk.start_level == decode_dynk::kInitialLevel && d.dynk.initial_ema == 200u &&
              d.dynk.half_life == decode_dynk::kHalfLifeSteps && d.dynk.hysteresis == 8u,
          "dynamic K scalars differ from include/kimi_decode_dynk.h");
    for (uint32_t i = 0; i < 5u; ++i)
        CHECK(int(d.dynk.breaks[i]) == decode_dynk::kBreaks[i], "dynk.break.%u", i);
    CHECK(d.compiled == policy::kCompiledPolicyFile, "compiled switches 0x%x", d.compiled);
    CHECK(policy::validate(d).empty(), "defaults fail validation: %s", policy::validate(d).c_str());

    CHECK(same_bytes(parse_ok(""), d), "empty file changes the record");
    CHECK(same_bytes(parse_ok("# only a comment\n\n   \t\n# horizon.row_ms=9\n"), d), "comment-only file");
    const std::string echoed = echo_text(d);
    CHECK(same_bytes(parse_ok(echoed), d), "echoed defaults do not parse back to the same record");
    // Every default given explicitly (the echo lists every key once).
    size_t keys = 0;
    for (char c : echoed) keys += c == '=';
    CHECK(keys >= policy::fields().size(), "echo lists %zu of %zu keys", keys, policy::fields().size());

    const auto r = policy::make_record(d);
    CHECK(r.magic == policy::kRecordMagic && r.version == policy::kRecordVersion &&
              r.bytes == sizeof(PolicyParams) && sizeof(r) == 16u + sizeof(PolicyParams),
          "record header");
    CHECK(std::memcmp(&r.magic, "KIMIPL01", 8) == 0, "record magic bytes");
    const uint64_t hd = policy::hash(d);
    std::printf("  default record %zu bytes, hash 0x%016llx\n", sizeof(r), (unsigned long long)hd);
    if (spec_boost::spec_horizon_cost_is_default() && decode_dynk::kFixedLevel < 0) {
        // Pinned: a change of any default, of the layout or of the key set must update this value deliberately.
        constexpr uint64_t kDefaultHash = 0x74fc579d05511115ull;
        CHECK(hd == kDefaultHash, "default policy hash 0x%016llx, pinned 0x%016llx",
              (unsigned long long)hd, (unsigned long long)kDefaultHash);
    }
}

void test_parse_values() {
    std::printf("[TEST] policy: every key parses, values land in their fields, echo round-trips\n");
    const std::string text =
        "horizon.step_ms = 84.6   # trailing comment\n"
        "horizon.row_ms=5.39\n"
        "  horizon.turbo_step_ms=70\n"
        "horizon.turbo_row_ms=3.5\r\n"
        "horizon.default_rows=8\nhorizon.low_conf_rows=3\nhorizon.min_rows=2\nhorizon.max_rows=16\n"
        "horizon.low_conf=0.3\nhorizon.deep_conf=0.75\n"
        "horizon.exit_ref_p=0.1\nhorizon.entry_ref_p=0.3\nhorizon.floor_ref_p=0.2\n"
        "dynk.start_level=3\ndynk.initial_ema=250\ndynk.half_life=16\n"
        "dynk.break.0=120\ndynk.break.1=170\ndynk.break.2=220\ndynk.break.3=270\ndynk.break.4=320\n"
        "dynk.hysteresis=10\n";
    const PolicyParams p = parse_ok(text);
    const auto& h = p.horizon;
    CHECK(h.step_ms == 84.6f && h.row_ms == 5.39f && h.turbo_step_ms == 70.0f && h.turbo_row_ms == 3.5f,
          "cost pairs %.9g %.9g %.9g %.9g", double(h.step_ms), double(h.row_ms), double(h.turbo_step_ms),
          double(h.turbo_row_ms));
    CHECK(h.default_rows == 8u && h.low_conf_rows == 3u && h.min_rows == 2u && h.max_rows == 16u, "rows");
    CHECK(h.low_conf == 0.3f && h.deep_conf == 0.75f && h.exit_ref_p == 0.1f && h.entry_ref_p == 0.3f &&
              h.floor_ref_p == 0.2f, "gates");
    CHECK(p.dynk.start_level == 3u && p.dynk.initial_ema == 250u && p.dynk.half_life == 16u &&
              p.dynk.hysteresis == 10u && p.dynk.breaks[0] == 120u && p.dynk.breaks[4] == 320u, "dynk");
    CHECK(same_bytes(parse_ok(echo_text(p)), p), "echo of a parsed file does not round-trip");
    // Keys not given keep their value: a partial file over defaults.
    const PolicyParams partial = parse_ok("horizon.row_ms=7.5\n");
    PolicyParams want{};
    want.horizon.row_ms = 7.5f;
    CHECK(same_bytes(partial, want), "partial file changed more than its key");
}

void test_parse_errors() {
    std::printf("[TEST] policy: malformed files are refused with the line and the reason\n");
    const struct {
        const char* text;
        const char* needle;
    } cases[] = {
        {"horizon.rowms=7\n", "unknown key"},
        {"horizon.row_ms=7\nhorizon.row_ms=7\n", "given twice"},
        {"horizon.row_ms\n", "expected <key>=<value>"},
        {"horizon.row_ms=\n", "empty value"},
        {"horizon.row_ms=7ms\n", "finite number"},
        {"horizon.row_ms=nan\n", "finite number"},
        {"horizon.row_ms=inf\n", "finite number"},
        {"horizon.default_rows=6.5\n", "unsigned integer"},
        {"horizon.default_rows=-6\n", "unsigned integer"},
        {"horizon.default_rows=99999999999\n", "unsigned integer"},
        {"horizon.row_ms=0.1\n", "outside"},
        {"horizon.max_rows=17\n", "outside"},
        {"horizon.low_conf=1.5\n", "outside"},
        {"dynk.start_level=6\n", "outside"},
        {"horizon.step_ms=30\nhorizon.row_ms=7\n", "step > 5 * row"},
        {"horizon.turbo_step_ms=20\nhorizon.turbo_row_ms=4.5\n", "step > 5 * row"},
        {"horizon.max_rows=4\n", "max_rows must be >="},
        {"horizon.min_rows=7\n", "<= horizon.default_rows"},
        {"dynk.break.2=180\n", "must increase"},
        {"dynk.hysteresis=40\n", "must increase"},
        {"dynk.break.0=5\ndynk.hysteresis=8\n", "must exceed"},
        {"wide.max_bet=32\n", "wide-copy bet section is reserved"},
    };
    for (const auto& c : cases) {
        const std::string err = parse_err(c.text);
        CHECK(err.find(c.needle) != std::string::npos, "error for '%s' is '%s' (expected '%s')", c.text, err.c_str(),
              c.needle);
    }
    CHECK(parse_err("\n\n# x\nhorizon.bogus=1\n").rfind("line 4:", 0) == 0, "line number of the error");
    PolicyParams p{};
    std::string err;
    CHECK(!policy::load_file("/nonexistent/kimi-policy.kv", p, &err) && err.find("cannot open") == 0,
          "missing file: %s", err.c_str());
}

// Each single knob change moves the hash, and the mismatch report names that knob and nothing else.
void test_hash_and_diff() {
    std::printf("[TEST] policy: every knob is in the record and the hash; the mismatch report names it\n");
    const PolicyParams d{};
    std::set<uint64_t> hashes{policy::hash(d)};
    for (const auto& f : policy::fields()) {
        PolicyParams p = d;
        const double v = policy::value_at(d, f);
        const double nv = v + 1.0 <= f.hi ? v + 1.0 : v - 1.0;
        uint32_t word = 0;
        if (f.kind == policy::Kind::U32) word = uint32_t(nv);
        else {
            const float x = float(f.hi - f.lo <= 1.0 ? (v + 0.01 <= f.hi ? v + 0.01 : v - 0.01) : nv);
            std::memcpy(&word, &x, 4);
        }
        std::memcpy(reinterpret_cast<unsigned char*>(&p) + f.offset, &word, 4);
        CHECK(!same_bytes(p, d), "%s does not change the record", f.name.c_str());
        hashes.insert(policy::hash(p));
        char* buf = nullptr;
        size_t len = 0;
        FILE* m = open_memstream(&buf, &len);
        const uint32_t n = policy::print_diff(m, "[r1]", policy::make_record(p), policy::make_record(d));
        std::fclose(m);
        const std::string out(buf, len);
        std::free(buf);
        CHECK(n == 1u && out.find(f.name + ":") != std::string::npos, "diff for %s: n=%u '%s'", f.name.c_str(), n,
              out.c_str());
    }
    CHECK(hashes.size() == policy::fields().size() + 1u, "%zu distinct hashes for %zu knobs + default",
          hashes.size(), policy::fields().size());
    PolicyParams other = d;
    other.compiled ^= 2u;
    CHECK(policy::hash(other) != policy::hash(d), "compiled switches are not hashed");
    auto r = policy::make_record(d), r2 = r;
    r2.version++;
    char* buf = nullptr;
    size_t len = 0;
    FILE* m = open_memstream(&buf, &len);
    CHECK(policy::print_diff(m, "[r1]", r, r2) == 1u, "layout mismatch report");
    std::fclose(m);
    std::free(buf);
}

// ---- Horizon decisions: the corpus of spec_boost_v7/test_spec_horizon_host.cpp. ----
DSparkDraftTree tree_from_paths(const std::vector<float>& paths, float c0, float c1, float c2) {
    DSparkDraftTree t{};
    t.beam_passes_used = 1u;
    t.num_nodes = uint32_t(paths.size());
    for (uint32_t i = 0u; i < t.num_nodes; i++) {
        t.tokens[i] = 1000u + i;
        t.parents[i] = (i == 0u) ? -1 : 0;
        t.path_prob[i] = paths[i];
        t.draft_prob[i] = paths[i];
    }
    t.step_conf[0] = c0;
    t.step_conf[1] = c1;
    t.step_conf[2] = c2;
    for (uint32_t d = 3u; d < DSPARK_BLOCK_SIZE; d++) t.step_conf[d] = c2;
    return t;
}

struct HorizonCase {
    DSparkDraftTree tree;
    uint32_t cap;
};

std::vector<HorizonCase> horizon_corpus() {
    std::vector<HorizonCase> cases;
    uint64_t s = 0x2545F4914F6CDD1Dull;
    const auto r = [&s]() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return float(s >> 40) * (1.0f / float(1u << 24));
    };
    for (uint32_t ai = 0u; ai < 40u; ai++) {
        std::vector<float> paths(16u, 1.0f);
        for (uint32_t i = 1u; i < 16u; i++) paths[i] = paths[i - 1u] * (0.20f + 0.02f * float(ai));
        for (float c : {0.2f, 0.5f, 0.75f, 0.95f}) {
            for (uint32_t cap : {16u, 12u, 8u, 7u, 6u, 5u, 4u, 3u}) cases.push_back({tree_from_paths(paths, c, c, c), cap});
        }
    }
    for (uint32_t it = 0u; it < 20000u; it++) {
        const uint32_t n = 1u + uint32_t(r() * 15.99f);
        std::vector<float> paths(n);
        paths[0] = 1.0f;
        float p = 1.0f;
        for (uint32_t i = 1u; i < n; i++) {
            p *= 0.45f + 0.55f * r();
            paths[i] = p;
        }
        if (r() < 0.3f) std::sort(paths.begin() + 1, paths.end(), [](float a, float b) { return a > b; });
        const float c0 = r(), c1 = 0.5f + 0.5f * r(), c2 = 0.5f + 0.5f * r();
        const uint32_t cap = 1u + uint32_t(r() * 15.99f);
        cases.push_back({tree_from_paths(paths, c0, c1, c2), cap});
    }
    return cases;
}

// The engine's constant form (KimiEngine::choose_verify_budget without KIMI_POLICY_FILE).
spec_boost::SpecHorizonPolicy constant_policy(bool turbo, bool static_buckets) {
    spec_boost::SpecHorizonPolicy p = turbo ? spec_boost::spec_horizon_turbo_edv_policy() : spec_boost::SpecHorizonPolicy{};
    p.low_conf = 0.35f;
    p.deep_conf = 0.80f;
    p.static_buckets = static_buckets;
    return p;
}

constexpr uint64_t kHorizonGoldenFingerprint = KIMI_HORIZON_CONF_FLOOR ? 0x41d1a9c7d87f6299ull : 0x68f336560c09cf19ull;

void test_horizon_defaults() {
    std::printf("[TEST] policy: default parameters reproduce every compiled horizon decision\n");
    policy::apply(PolicyParams{}, false);
    const auto cases = horizon_corpus();
    uint32_t diff = 0, total = 0;
    uint64_t h = 0xcbf29ce484222325ull;
    for (const auto& c : cases) {
        for (bool turbo : {false, true}) {
            for (bool sb : {true, false}) {
                auto p = policy::horizon_policy(turbo, 0u);
                p.static_buckets = sb;
                const uint32_t got = spec_boost::spec_horizon_rows(c.tree, true, c.cap, p);
                const uint32_t want = spec_boost::spec_horizon_rows(c.tree, true, c.cap, constant_policy(turbo, sb));
                diff += got != want;
                ++total;
                h ^= uint64_t(got);
                h *= 0x100000001b3ull;
                // Without a confidence head both fall back to default_rows.
                diff += spec_boost::spec_horizon_rows(c.tree, false, c.cap, p) !=
                        spec_boost::spec_horizon_rows(c.tree, false, c.cap, constant_policy(turbo, sb));
            }
        }
    }
    CHECK(diff == 0u, "%u of %u decisions differ from the compiled policy", diff, total);
    if (spec_boost::spec_horizon_cost_is_default()) {
        CHECK(h == kHorizonGoldenFingerprint, "decision table fingerprint 0x%016llx, golden 0x%016llx",
              (unsigned long long)h, (unsigned long long)kHorizonGoldenFingerprint);
    }
    // The built policies are field-for-field the compiled ones.
    for (bool turbo : {false, true}) {
        const auto a = policy::horizon_policy(turbo, 0u), b = constant_policy(turbo, true);
        CHECK(a.step_ms == b.step_ms && a.row_ms == b.row_ms && a.exit_path_p == b.exit_path_p &&
                  a.deep_entry_p == b.deep_entry_p && a.deep_floor_p == b.deep_floor_p &&
                  a.default_rows == b.default_rows && a.low_conf_rows == b.low_conf_rows &&
                  a.min_rows == b.min_rows && a.max_rows == b.max_rows && a.low_conf == b.low_conf &&
                  a.deep_conf == b.deep_conf,
              "%s policy fields differ", turbo ? "--turbo" : "default");
    }

    // A file's cost pair acts as spec_horizon_policy_for_cost of that pair (same gate scaling).
    policy::apply(parse_ok("horizon.step_ms=84.6\nhorizon.row_ms=5.39\n"), true);
    diff = 0;
    for (const auto& c : cases) {
        auto p = policy::horizon_policy(false, 0u), q = spec_boost::spec_horizon_policy_for_cost(84.6f, 5.39f);
        q.low_conf = 0.35f;
        q.deep_conf = 0.80f;
        diff += spec_boost::spec_horizon_rows(c.tree, true, c.cap, p) != spec_boost::spec_horizon_rows(c.tree, true, c.cap, q);
    }
    CHECK(diff == 0u, "%u decisions of the file pair differ from spec_horizon_policy_for_cost", diff);
    policy::apply(PolicyParams{}, false);
}

// The constant form of decode_dynk::Policy::commit, for comparison.
struct ConstantDynk {
    int ema = decode_dynk::kInitialEma;
    uint8_t level = decode_dynk::kInitialLevel;
    int breaks[5] = {decode_dynk::kBreaks[0], decode_dynk::kBreaks[1], decode_dynk::kBreaks[2], decode_dynk::kBreaks[3],
                     decode_dynk::kBreaks[4]};
    int hysteresis = decode_dynk::kHysteresis;
    int weight = decode_dynk::ema_weight();
    void commit(uint32_t a) {
        using namespace decode_dynk;
        if constexpr (kFixedLevel < 0) {
            ema = int(((kScale - weight) * int64_t(ema) + weight * int64_t(a) * kScale + kScale / 2) / kScale);
            while (level + 1u < kLevels && ema >= (breaks[level] + hysteresis) * (kScale / 100)) ++level;
            while (level && ema <= (breaks[level - 1] - hysteresis) * (kScale / 100)) --level;
        }
    }
};

void test_dynk() {
    std::printf("[TEST] policy: adaptive dynamic K with default parameters equals the constant form\n");
    uint64_t s = 0x9E3779B97F4A7C15ull;
    const auto draw = [&s]() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return uint32_t(s % 8u);
    };
    policy::apply(PolicyParams{}, false);
    {
        decode_dynk::Policy tuned;
        ConstantDynk ref;
        CHECK(tuned.ema == ref.ema && tuned.level == ref.level, "initial state");
        CHECK(decode_dynk::tuned_weight() == decode_dynk::ema_weight(), "EMA weight %d vs %d",
              decode_dynk::tuned_weight(), decode_dynk::ema_weight());
        uint32_t bad = 0, moves = 0;
        for (int i = 0; i < 20000; ++i) {
            const uint32_t a = (i / 300) % 2 ? draw() : draw() % 3u;  // phases of easy and hard text
            const uint8_t before = tuned.level;
            tuned.commit(a);
            ref.commit(a);
            bad += tuned.ema != ref.ema || tuned.level != ref.level;
            moves += tuned.level != before;
        }
        CHECK(bad == 0u, "%u steps differ", bad);
        if (decode_dynk::kFixedLevel < 0) CHECK(moves > 10u, "only %u level changes: weak coverage", moves);
    }
    // A file's tuning: start level, EMA, half-life, breakpoints and hysteresis all act (adaptive builds).
    if constexpr (decode_dynk::kFixedLevel < 0) {
        const PolicyParams p = parse_ok("dynk.start_level=4\ndynk.initial_ema=300\ndynk.half_life=4\n"
                                        "dynk.break.0=100\ndynk.break.1=150\ndynk.break.2=200\ndynk.break.3=250\n"
                                        "dynk.break.4=300\ndynk.hysteresis=5\n");
        policy::apply(p, true);
        decode_dynk::Policy tuned;
        ConstantDynk ref;
        ref.ema = 300 * (decode_dynk::kScale / 100);
        ref.level = 4;
        for (int i = 0; i < 5; ++i) ref.breaks[i] = int(p.dynk.breaks[i]);
        ref.hysteresis = 5;
        ref.weight = int(std::lround(decode_dynk::kScale * (1.0 - std::exp2(-1.0 / 4.0))));
        CHECK(tuned.ema == ref.ema && tuned.level == ref.level, "tuned initial state %d/%u vs %d/%u", tuned.ema,
              tuned.level, ref.ema, ref.level);
        uint32_t bad = 0;
        for (int i = 0; i < 5000; ++i) {
            const uint32_t a = draw();
            tuned.commit(a);
            ref.commit(a);
            bad += tuned.ema != ref.ema || tuned.level != ref.level;
        }
        CHECK(bad == 0u, "%u tuned steps differ from the reference with the file's values", bad);
    } else {
        const std::string other = "dynk.start_level=" + std::to_string((decode_dynk::kInitialLevel + 1u) % 6u) + "\n";
        CHECK(parse_err(other).find("fixes the level") != std::string::npos,
              "a fixed-level build accepted another start level");
    }
    policy::apply(PolicyParams{}, false);
}

}  // namespace

int main() {
    test_defaults();
    test_parse_values();
    test_parse_errors();
    test_hash_and_diff();
    test_horizon_defaults();
    test_dynk();
    if (g_fail) {
        std::printf("[FAIL] test_policy_host: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("[PASS] test_policy_host\n");
    return 0;
}
