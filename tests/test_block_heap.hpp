#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <print>
#include <random>
#include <vector>
#include "../block_heap.hpp"

namespace test_bh
{

struct PackedBucketEntry
{
    uint16_t pool_idx;
    uint16_t bucket_id;

    bool operator==(const PackedBucketEntry &) const = default;
    auto operator<=>(const PackedBucketEntry &other) const noexcept
    {
        return std::bit_cast<uint32_t>(*this) <=> std::bit_cast<uint32_t>(other);
    }
};

template <IndexableKey KeyT, uint32_t CAP, typename Compare, KeyT EMPTY_KEY>
void verify_heap_invariants(
    const BlockHeap<KeyT, CAP, Compare, EMPTY_KEY> &heap,
    const std::vector<uint16_t> &pos_map,
    const std::vector<KeyT> &entries,
    auto &&extract_id)
{
    using RawKey = RawKeyOf<KeyT>;
    constexpr uint32_t root = BlockHeap<KeyT, CAP, Compare, EMPTY_KEY>::root_pos();

    uint32_t n = heap.size();
    uint32_t end = root + n;
    uint32_t active_in_map = 0;

    for (uint32_t id = 0; id < pos_map.size(); ++id)
    {
        uint16_t pos = pos_map[id];
        if (pos != 0)
        {
            assert(pos >= root && pos < end);
            assert(std::bit_cast<RawKey>(heap.at(pos)) == std::bit_cast<RawKey>(entries[id]));
            assert(extract_id(heap.at(pos)) == id);
            ++active_in_map;
        }
    }
    assert(active_in_map == n);

    for (uint32_t pos = root + 1; pos < end; ++pos)
    {
        uint32_t parent = pos / BlockHeap<KeyT, CAP, Compare, EMPTY_KEY>::branching_factor() + (root - 1);
        assert(!Compare{}(std::bit_cast<RawKey>(heap.at(pos)), std::bit_cast<RawKey>(heap.at(parent))));
    }
}

template <IndexableKey KeyT, uint32_t CAP, typename Compare>
void run_heap_suite(const char *label)
{
    using RawKey = RawKeyOf<KeyT>;
    constexpr bool IS_MIN = Compare{}(RawKey{0}, RawKey{1});
    constexpr KeyT EMPTY_KEY = std::bit_cast<KeyT>(IS_MIN ? static_cast<RawKey>(~RawKey{0}) : RawKey{0});

    constexpr uint32_t TOTAL_BITS = sizeof(RawKey) * 8;
    constexpr uint32_t ID_BITS = (sizeof(RawKey) == 1) ? 4 : (sizeof(RawKey) == 2 ? 7 : 10);
    constexpr uint32_t KEY_BITS = TOTAL_BITS - ID_BITS;
    constexpr RawKey ID_MASK = static_cast<RawKey>((1ULL << ID_BITS) - 1);
    constexpr uint32_t MAX_ID = (1U << ID_BITS) - 2;

    auto make_entry = [](uint64_t key_part, uint32_t id) -> KeyT
    {
        RawKey raw = static_cast<RawKey>((key_part << ID_BITS) | (id & ID_MASK));
        return std::bit_cast<KeyT>(raw);
    };

    auto unpack_id = [](KeyT entry) -> uint32_t
    {
        return static_cast<uint32_t>(std::bit_cast<RawKey>(entry) & ID_MASK);
    };

    auto ref_comp = [](const KeyT &a, const KeyT &b) -> bool
    {
        return Compare{}(std::bit_cast<RawKey>(a), std::bit_cast<RawKey>(b));
    };

    BlockHeap<KeyT, CAP, Compare, EMPTY_KEY> heap;
    std::vector<uint16_t> pos_map(MAX_ID + 1, 0);
    std::vector<KeyT> entries(MAX_ID + 1);
    std::vector<KeyT> ref;

    auto on_move = [&](KeyT entry, uint16_t new_pos) noexcept
    {
        pos_map[unpack_id(entry)] = new_pos;
    };

    assert(heap.empty());

    std::mt19937_64 rng(1337);
    const uint32_t push_count = std::min<uint32_t>(MAX_ID, CAP - 32);
    const uint64_t max_key = (1ULL << KEY_BITS) - 1;

    // 1. Randomized push across multiple B-ary tree levels
    for (uint32_t id = 0; id < push_count; ++id)
    {
        uint64_t lo = max_key / 5 + 1;
        uint64_t hi = (max_key * 4) / 5;
        uint64_t k = lo + (rng() % std::max<uint64_t>(1, hi - lo));

        KeyT entry = make_entry(k, id);
        entries[id] = entry;

        heap.push(entry, on_move);
        ref.push_back(entry);
        std::sort(ref.begin(), ref.end(), ref_comp);

        assert(std::bit_cast<RawKey>(heap.peek()) == std::bit_cast<RawKey>(ref.front()));
        verify_heap_invariants(heap, pos_map, entries, unpack_id);
    }

    // 2. Arbitrary-position remove() exercising both sift_up and sift_down
    std::vector<uint32_t> active_ids;
    for (uint32_t id = 0; id < push_count; ++id)
        active_ids.push_back(id);
    std::shuffle(active_ids.begin(), active_ids.end(), rng);

    const uint32_t remove_count = push_count / 2;
    for (uint32_t i = 0; i < remove_count; ++i)
    {
        uint32_t id = active_ids[i];
        uint16_t pos = pos_map[id];
        assert(pos != 0);

        heap.remove(pos, on_move);
        assert(pos_map[id] == 0);

        auto it = std::find_if(ref.begin(), ref.end(), [&](const KeyT &x)
        {
            return std::bit_cast<RawKey>(x) == std::bit_cast<RawKey>(entries[id]);
        });
        assert(it != ref.end());
        ref.erase(it);

        assert(std::bit_cast<RawKey>(heap.peek()) == std::bit_cast<RawKey>(ref.front()));
        verify_heap_invariants(heap, pos_map, entries, unpack_id);
    }

    // 3. push_front() inserting strictly better keys at the root
    const uint32_t room = CAP - heap.size();
    const uint32_t front_count = static_cast<uint32_t>(std::min<uint64_t>({MAX_ID - push_count, max_key / 6, room}));

    for (uint32_t j = 0; j < front_count; ++j)
    {
        uint32_t id = push_count + j;
        uint64_t k = IS_MIN ? (max_key / 5 - j) : ((max_key * 4) / 5 + 1 + j);

        KeyT entry = make_entry(k, id);
        entries[id] = entry;

        heap.push_front(entry, on_move);
        ref.insert(ref.begin(), entry);

        assert(std::bit_cast<RawKey>(heap.peek()) == std::bit_cast<RawKey>(ref.front()));
        verify_heap_invariants(heap, pos_map, entries, unpack_id);
    }

    // 4. replace_top() consuming root and inserting new entry in one sift_down
    if (!ref.empty() && push_count + front_count <= MAX_ID)
    {
        uint32_t id = push_count + front_count;
        uint64_t mid_k = max_key / 2;
        KeyT entry = make_entry(mid_k, id);
        entries[id] = entry;

        KeyT popped = heap.replace_top(entry, on_move);
        assert(std::bit_cast<RawKey>(popped) == std::bit_cast<RawKey>(ref.front()));
        assert(pos_map[unpack_id(popped)] == 0);

        ref.front() = entry;
        std::sort(ref.begin(), ref.end(), ref_comp);

        assert(std::bit_cast<RawKey>(heap.peek()) == std::bit_cast<RawKey>(ref.front()));
        verify_heap_invariants(heap, pos_map, entries, unpack_id);
    }

    // 5. Full pop() drain verifying exact sorted output and pos_map zeroing
    while (!ref.empty())
    {
        assert(!heap.empty());
        KeyT got = heap.pop(on_move);
        assert(std::bit_cast<RawKey>(got) == std::bit_cast<RawKey>(ref.front()));
        assert(pos_map[unpack_id(got)] == 0);

        ref.erase(ref.begin());
        verify_heap_invariants(heap, pos_map, entries, unpack_id);
    }

    assert(heap.empty());

    // 6. clear() resets non-empty heap cleanly
    heap.push(make_entry(max_key / 2, 0));
    assert(!heap.empty() && heap.size() == 1);
    heap.clear();
    assert(heap.empty() && heap.size() == 0);

    // Edge cases: full() capacity boundary, 1-element push_front/pop, and duplicate keys
    {
        BlockHeap<uint32_t, 32, std::less<>, UINT32_MAX> h;
        std::vector<uint16_t> pmap(32, 0);
        auto move_cb = [&](uint32_t e, uint16_t pos) noexcept { pmap[e & 0x1Fu] = pos; };

        // 1-element push_front -> pop
        h.push_front((50u << 5) | 0u, move_cb);
        assert(h.size() == 1 && !h.full() && pmap[0] == h.root_pos());
        assert(h.pop(move_cb) == ((50u << 5) | 0u) && h.empty() && pmap[0] == 0);

        // Fill to capacity() with duplicate keys (key=100 for ids 0..15, key=200 for ids 16..31)
        for (uint32_t id = 0; id < 32; ++id)
            h.push((((id < 16 ? 100u : 200u) << 5) | id), move_cb);
        assert(h.full() && h.size() == 32);

        // Remove internal nodes & replace_top under duplicate children, then drain all 32
        h.remove(pmap[3], move_cb);
        assert(!h.full() && pmap[3] == 0);
        uint32_t drained = 0;
        uint32_t prev_key = 0;
        while (!h.empty())
        {
            uint32_t cur = h.pop(move_cb);
            assert((cur >> 5) >= prev_key);
            prev_key = cur >> 5;
            ++drained;
        }
        assert(drained == 31);
    }

    std::println("[PASS] {} (B={})", label, BlockHeap<KeyT, CAP, Compare, EMPTY_KEY>::branching_factor());
}

} // namespace test_bh

inline void test_block_heap()
{
    using namespace test_bh;
    run_heap_suite<uint8_t, 64, std::less<>>("BlockHeap<uint8_t, 64, std::less<>>");
    run_heap_suite<uint8_t, 64, std::greater<>>("BlockHeap<uint8_t, 64, std::greater<>>");

    run_heap_suite<uint16_t, 128, std::less<>>("BlockHeap<uint16_t, 128, std::less<>>");
    run_heap_suite<uint16_t, 128, std::greater<>>("BlockHeap<uint16_t, 128, std::greater<>>");

    run_heap_suite<uint32_t, 256, std::less<>>("BlockHeap<uint32_t, 256, std::less<>>");
    run_heap_suite<uint32_t, 256, std::greater<>>("BlockHeap<uint32_t, 256, std::greater<>>");

    run_heap_suite<uint64_t, 256, std::less<>>("BlockHeap<uint64_t, 256, std::less<>>");
    run_heap_suite<uint64_t, 256, std::greater<>>("BlockHeap<uint64_t, 256, std::greater<>>");

    run_heap_suite<PackedBucketEntry, 256, std::less<>>("BlockHeap<PackedBucketEntry, 256, std::less<>>");
    run_heap_suite<PackedBucketEntry, 256, std::greater<>>("BlockHeap<PackedBucketEntry, 256, std::greater<>>");
}
