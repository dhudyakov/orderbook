#pragma once
#include "../hash_map.hpp"
#include "profile_common.hpp"
#include <array>
#include <cstdint>
#include <cstring>
#include <meta>

namespace prof_hash
{

using Map64      = SimdBucketHashMap<uint64_t, uint64_t,    65536, UINT64_MAX>;
using Map32      = SimdBucketHashMap<uint32_t, uint64_t,    65536, UINT32_MAX>;
using Map64NP2   = SimdBucketHashMap<uint64_t, uint64_t,    65528, UINT64_MAX>;
using Map32NP2   = SimdBucketHashMap<uint32_t, uint64_t,    65520, UINT32_MAX>;
using MapNonSimd = SimdBucketHashMap<uint32_t, NonSimdVal , 65536, UINT32_MAX>;

// Compile-time key discovery via C++26 private-member reflection (0 runtime cost in SDE)
template <typename Map, typename Key, size_t Count>
consteval std::array<Key, Count> find_keys_in_group(uint32_t target_group)
{
    constexpr auto hash_group_fn = &[:find_member(^^Map, "hash_group"):];
    std::array<Key, Count> out{};
    size_t found = 0;
    for (Key k = 1; found < Count; ++k)
    {
        if (hash_group_fn(k) == target_group)
            out[found++] = k;
    }
    return out;
}

template <typename Map, typename Key>
void run_simd_scenarios()
{
    constexpr uint32_t LANES = 64u / sizeof(Key);
    constexpr auto g0 = find_keys_in_group<Map, Key, LANES * 2 + 4>(0);
    constexpr auto g1 = find_keys_in_group<Map, Key, LANES>(LANES);
    constexpr auto g2 = find_keys_in_group<Map, Key, LANES>(LANES * 2);

    [[gnu::used]] static uint64_t sink = 0;
    {
        static Map m;
        m.insert(g0[0], 100);
        trace_run<"find_1grp_hit">(m, [&](const auto &m) { m.find(g0[0], [&](uint64_t v) noexcept { sink = v; }); });
        trace_run<"find_1grp_empty_miss">(m, [&](const auto &m) { m.find(g0[1], [&](uint64_t v) noexcept { sink = v; }); });
    }
    {
        static Map m;
        for (uint32_t i = 0; i < LANES + 1; ++i) m.insert(g0[i], 100 + i);
        trace_run<"find_2grp_hit">(m, [&](const auto &m) { m.find(g0[LANES], [&](uint64_t v) noexcept { sink = v; }); });
    }
    {
        static Map m;
        for (uint32_t i = 0; i < LANES * 2; ++i) m.insert(g0[i], 100 + i);
        for (uint32_t i = 0; i < LANES; ++i)     m.insert(g2[i], 900 + i);
        trace_run<"find_2grp_pdist_miss">(m, [&](const auto &m) { m.find(g1[0], [&](uint64_t v) noexcept { sink = v; }); });
    }
    {
        static Map m;
        trace_run<"insert_1grp_clean">(m, [&](auto &m) { return m.insert(g0[0], 100); });
    }
    {
        static Map m;
        for (uint32_t i = 0; i < LANES; ++i) m.insert(g0[i], 100 + i);
        trace_run<"insert_2grp_clean">(m, [&](auto &m) { return m.insert(g0[LANES], 200); });
    }
    {
        static Map m;
        for (uint32_t i = 0; i < LANES; ++i) m.insert(g0[i], 100 + i);
        m.insert(g1[0], 500);
        trace_run<"insert_1blk_shift">(m, [&](auto &m) { return m.insert(g0[LANES], 200); });
    }
    {
        static Map m;
        for (uint32_t i = 0; i < 4; ++i) m.insert(g0[i], 100 + i);
        trace_run<"erase_1blk_shift">(m, [&](auto &m) { return m.erase(g0[0]); });
    }
    {
        static Map m;
        for (uint32_t i = 0; i < LANES + 3; ++i) m.insert(g0[i], 100 + i);
        trace_run<"erase_2blk_shift">(m, [&](auto &m) { return m.erase(g0[0]); });
    }
}

inline void run_nonsimd_scenarios()
{
    constexpr uint32_t LANES = 16;
    constexpr auto g0 = find_keys_in_group<MapNonSimd, uint32_t, LANES + 8>(0);
    constexpr auto g1 = find_keys_in_group<MapNonSimd, uint32_t, LANES>(LANES);

    {
        static MapNonSimd m;
        trace_run<"insert_1grp_clean">(m, [&](auto &m) { return m.insert(g0[0], NonSimdVal {100, 1000}); });
    }
    {
        static MapNonSimd m;
        for (uint32_t i = 0; i < LANES; ++i) m.insert(g0[i], NonSimdVal {i, i * 10});
        trace_run<"insert_2grp_clean">(m, [&](auto &m) { return m.insert(g0[LANES], NonSimdVal {200, 2000}); });
    }
    {
        static MapNonSimd m;
        for (uint32_t i = 0; i < LANES; ++i) m.insert(g0[i], NonSimdVal {i, i * 10});
        for (uint32_t i = 0; i < 8; ++i)     m.insert(g1[i], NonSimdVal {500 + i, 5000 + i});
        trace_run<"insert_1blk_shift">(m, [&](auto &m) { return m.insert(g0[LANES], NonSimdVal {200, 2000}); });
    }
    {
        static MapNonSimd m;
        for (uint32_t i = 0; i < 9; ++i) m.insert(g0[i], NonSimdVal {100 + i, 1000 + i});
        trace_run<"erase_1blk_shift">(m, [&](auto &m) { return m.erase(g0[0]); });
    }
    {
        static MapNonSimd m;
        for (uint32_t i = 0; i < LANES + 8; ++i) m.insert(g0[i], NonSimdVal {100 + i, 1000 + i});
        trace_run<"erase_2blk_shift">(m, [&](auto &m) { return m.erase(g0[0]); });
    }
}

} // namespace prof_hash

inline void profile_hash()
{
    alignas(64) volatile char warmup[64]{};
    std::memmove((void *)(warmup + 16), (const void *)warmup, 32);

    using namespace prof_hash;
    run_simd_scenarios<Map64,    uint64_t>();
    run_simd_scenarios<Map32,    uint32_t>();
    run_simd_scenarios<Map64NP2, uint64_t>();
    run_simd_scenarios<Map32NP2, uint32_t>();
    run_nonsimd_scenarios();

}
