#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <random>

#include "../block_heap.hpp"
#include "profile_common.hpp"

namespace prof_block_heap
{

template <typename KeyT, uint32_t CAP, typename Compare = std::less<>>
inline void profile_bh()
{
    constexpr bool IS_MIN    = Compare{}(KeyT{0}, KeyT{1});
    constexpr KeyT EMPTY_KEY = IS_MIN ? std::numeric_limits<KeyT>::max() : std::numeric_limits<KeyT>::lowest();
    using Heap               = BlockHeap<KeyT, CAP, Compare, EMPTY_KEY>;

    constexpr uint32_t FILL_CNT = CAP / 2;
    auto noop_move              = [](KeyT, uint32_t) noexcept {};

    auto populate = [&](Heap &h)
    {
        h.clear();
        std::mt19937_64 rng(1337);
        for (uint32_t i = 0; i < FILL_CNT; ++i)
        {
            KeyT k = static_cast<KeyT>(1000 + (rng() % 50000));
            h.push(k, noop_move);
        }
    };

    // 1. push (sift_up from leaf to root)
    {
        static Heap h;
        populate(h);
        const KeyT new_best = IS_MIN ? KeyT{10} : KeyT{100000};
        trace_run<"push">(h, [&](auto &heap) { heap.push(new_best, noop_move); });
    }

    // 2. push_front (root replacement + sift_up old root)
    {
        static Heap h;
        populate(h);
        const KeyT new_best = IS_MIN ? KeyT{10} : KeyT{100000};
        trace_run<"push_front">(h, [&](auto &heap) { heap.push_front(new_best, noop_move); });
    }

    // 3. pop (sift_down across full tree height)
    {
        static Heap h;
        populate(h);
        [[gnu::used]] static KeyT popped{};
        trace_run<"pop">(h, [&](auto &heap) { popped = heap.pop(noop_move); });
    }

    // 4. replace_top (fused pop + sift_down with worst-case key)
    {
        static Heap h;
        populate(h);
        const KeyT worst = IS_MIN ? KeyT{90000} : KeyT{10};
        [[gnu::used]] static KeyT popped{};
        trace_run<"replace_top">(h, [&](auto &heap) { popped = heap.replace_top(worst, noop_move); });
    }

    // 5. remove (mid-tree removal triggering sift_down)
    {
        static Heap h;
        populate(h);
        const uint32_t mid_pos = Heap::root_pos() + (FILL_CNT / 4);
        trace_run<"remove_mid">(h, [&](auto &heap) { heap.remove(mid_pos, noop_move); });
    }
}

} // namespace prof_block_heap

inline void profile_block_heap()
{
    using namespace prof_block_heap;
    profile_bh<uint64_t, 4096, std::less<>>();
    profile_bh<uint32_t, 4096, std::less<>>();
}
