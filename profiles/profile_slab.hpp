#pragma once

#include <cstdint>
#include "../object_pool.hpp"
#include "profile_common.hpp"

namespace prof_slab
{

struct SlabHeader { uint64_t tag; };

template <typename T, size_t SLAB_SIZE>
inline void profile_slab_variant()
{
    using S = Slab<SlabHeader, T, SLAB_SIZE>;
    [[gnu::used]] static uint32_t sink = 0;

    // 1. allocate (fast path, leaf stays non-full, lane 0)
    {
        static S s;
        s = S{};
        trace_run<"allocate (fast path, leaf stays non-full)">(s, [&](auto &slab) { sink = slab.allocate(T{42}); });
    }

    // 2. allocate (cross-lane extraction, lane 7)
    if constexpr (S::SLOT_COUNT > 448uz)
    {
        static S s;
        s = S{};
        for (uint32_t i = 0; i < 448; ++i)
            (void)s.allocate(T{i});
        trace_run<"allocate (lane 7 extraction)">(s, [&](auto &slab) { sink = slab.allocate(T{99}); });
    }

    // 3. allocate (leaf exhausted -> update tier2)
    {
        static S s;
        s = S{};
        for (uint32_t i = 0; i < S::SLOT_COUNT - 1uz; ++i)
            (void)s.allocate(T{i});
        trace_run<"allocate (leaf exhausted -> update tier2)">(s, [&](auto &slab) { sink = slab.allocate(T{99}); });
    }

    // 4. deallocate (fast path, leaf already non-full)
    {
        static S s;
        s = S{};
        uint32_t idx = s.allocate(T{1});
        (void)s.allocate(T{2});
        trace_run<"deallocate (fast path, leaf already non-full)">(s, [&](auto &slab) { return slab.deallocate(idx); });
    }

    // 5. deallocate (leaf reopened -> update tier2)
    {
        static S s;
        s = S{};
        for (uint32_t i = 0; i < S::SLOT_COUNT; ++i)
            (void)s.allocate(T{i});
        trace_run<"deallocate (leaf reopened -> update tier2)">(s, [&](auto &slab) { return slab.deallocate(0); });
    }

    // 6. aggregate queries & iteration (size, empty, for_each_allocated)
    if constexpr (S::TIER1_LINES <= 8uz)
    {
        static S s;
        s = S{};
        for (uint32_t i = 0; i < 64; ++i)
            (void)s.allocate(T{i});
        [[gnu::used]] static size_t cnt   = 0;
        [[gnu::used]] static bool emp     = false;
        [[gnu::used]] static uint64_t sum = 0;
        trace_run<"size">(s, [&](const auto &slab) { cnt = slab.size(); });
        trace_run<"empty">(s, [&](const auto &slab) { emp = slab.empty(); });
        trace_run<"for_each_allocated (64 items)">(s, [&](const auto &slab) {
            slab.for_each_allocated([&](const T &v) noexcept { sum += static_cast<uint64_t>(v); });
        });
    }
}
}

inline void profile_slab()
{
    using namespace prof_slab;
    profile_slab_variant<uint64_t, 4096>();   // 1 leaf line (503 slots, TIER1_LINES == 1)
    profile_slab_variant<uint64_t, 32768>();  // 8 leaf lines (4087 slots, TIER1_LINES <= 64)
    profile_slab_variant<uint64_t, 524288>(); // 128 leaf lines (65407 slots, TIER1_LINES > 64 -> tier2.first_avail())
}

