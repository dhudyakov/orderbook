#pragma once

#include <cassert>
#include <map>
#include <random>
#include <vector>
#include <optional>
#include <print>
#include "../masked_array.hpp"

struct QuoteData32
{
    uint32_t qty;
    bool operator==(const QuoteData32 &) const = default;
};

struct QuoteData64
{
    uint32_t qty;
    uint32_t order_count;
    bool operator==(const QuoteData64 &) const = default;
};

struct LargeQuote24
{
    uint64_t total_qty = 0;
    uint64_t implied_qty = 0;
    uint64_t order_count = 0;
    bool operator==(const LargeQuote24 &) const = default;
};


struct TrackedOrderList
{
    static inline int live_objects = 0;

    int id = 0;
    std::vector<uint64_t> orders;

    TrackedOrderList() noexcept { ++live_objects; }
    explicit TrackedOrderList(int i, std::initializer_list<uint64_t> list)
        : id(i), orders(list) { ++live_objects; }

    TrackedOrderList(const TrackedOrderList &) = delete;
    TrackedOrderList &operator=(const TrackedOrderList &) = delete;

    TrackedOrderList(TrackedOrderList &&other) noexcept
        : id(other.id), orders(std::move(other.orders))
    {
        other.id = 0;
        ++live_objects;
    }

    TrackedOrderList &operator=(TrackedOrderList &&other) noexcept
    {
        if (this != &other)
        {
            id = other.id;
            orders = std::move(other.orders);
            other.id = 0;
        }
        return *this;
    }

    ~TrackedOrderList() noexcept { --live_objects; }
};

template <uint32_t CAPACITY, typename PriceT, typename LevelData, typename Compare = std::less<>>
void test_masked_array_suite(const char *label)
{
    MaskedArray<CAPACITY, PriceT, LevelData> arr;
    std::array<std::optional<std::pair<PriceT, LevelData>>, CAPACITY> ref{};
    std::mt19937_64 rng(12345);

    auto make_val = [](uint32_t seed) -> std::pair<PriceT, LevelData>
    {
        PriceT p = static_cast<PriceT>(1000 + seed);
        if constexpr (std::is_same_v<LevelData, QuoteData32>)
        {
            return {p, QuoteData32{seed}};
        }
        else if constexpr (std::is_same_v<LevelData, QuoteData64>)
        {
            return {p, QuoteData64{seed, 1 + (seed % 9)}};
        }
        else if constexpr (std::is_same_v<LevelData, LargeQuote24>)
        {
            return {p, LargeQuote24{seed, seed * 2, 1 + (seed % 5)}};
        }
        else
        {
            return {p, TrackedOrderList{static_cast<int>(seed), {seed, seed + 1, seed + 2}}};
        }
    };

    auto eq_data = [](const LevelData &a, const LevelData &b) -> bool
    {
        if constexpr (std::is_same_v<LevelData, TrackedOrderList>)
        {
            return a.id == b.id && a.orders == b.orders;
        }
        else
        {
            return a == b;
        }
    };
    auto clear_ref = [&]()
    {
        for (auto &slot : ref)
            slot.reset();
    };
    auto verify = [&]()
    {
        uint64_t expected_mask = 0;
        for (uint32_t i = 0; i < CAPACITY; ++i)
        {
            if (ref[i].has_value())
            {
                expected_mask |= (1ULL << i);
                if (arr.template get<0>(i) != ref[i]->first)
                {
                    std::println("FAIL [{}] key mismatch at slot {}", label, i);
                    assert(false);
                }
                if (!eq_data(arr.template get<1>(i), ref[i]->second))
                {
                    std::println("FAIL [{}] data mismatch at slot {}", label, i);
                    assert(false);
                }
            }
        }
        if (arr.active_mask != expected_mask)
        {
            std::println("FAIL [{}] mask got={:#x} expected={:#x}\n", label, arr.active_mask, expected_mask);
            assert(false);
        }
        assert(arr.count() == static_cast<uint32_t>(std::popcount(expected_mask)));
        assert(arr.is_empty() == (expected_mask == 0));
    };

    // 1. Deterministic sparse shifts: bit 0 gap, cross-register shifts (7->8, 15->16), empty-slot remove
    {
        auto [p0, d0] = make_val(1);
        arr.set(2, p0, std::move(d0));
        ref[2] = make_val(1);

        auto [p1, d1] = make_val(2);
        arr.set(10, p1, std::move(d1));
        ref[10] = make_val(2);
        verify();

        // Insert at pos 5 (between sparse slots 2 and 10; shifts 10 -> 11 across ZMM boundary 7/8)
        auto [p2, d2] = make_val(3);
        arr.insert_at(5, p2, std::move(d2));
        for (uint32_t i = CAPACITY - 1; i > 5; --i)
            ref[i] = std::move(ref[i - 1]);
        ref[5] = make_val(3);
        verify();

        // Remove an EMPTY gap slot (pos 3, between 2 and 5; shifts 5->4 and 11->10)
        arr.remove_at(3);
        for (uint32_t i = 3; i + 1 < CAPACITY; ++i)
            ref[i] = std::move(ref[i + 1]);
        ref[CAPACITY - 1].reset();
        verify();

        // Remove an OCCUPIED slot (pos 4; shifts 10 -> 9)
        arr.remove_at(4);
        for (uint32_t i = 4; i + 1 < CAPACITY; ++i)
            ref[i] = std::move(ref[i + 1]);
        ref[CAPACITY - 1].reset();
        verify();

        // Verify get<1> returns mutable lvalue reference LevelData& for non-SIMD columns
        if constexpr (!FastSimdElem<LevelData>)
        {
            arr.set(4, PriceT{777}, make_val(7).second);
            if constexpr (std::is_same_v<LevelData, LargeQuote24>)
            {
                arr.template get<1>(4).total_qty += 100;
                assert(arr.template get<1>(4).total_qty == 107);
            }
            else
            {
                arr.template get<1>(4).orders.push_back(999);
                assert(arr.template get<1>(4).orders.back() == 999);
            }
        }

        arr.clear();
        clear_ref();
        verify();
    }

    // 2. Sparse lower_bound_or_find (ExactOnly = false and ExactOnly = true)
    {
        constexpr bool IS_MIN = Compare{}(PriceT{0}, PriceT{1});
        constexpr uint32_t SPARSE_SLOTS[] = {1, 5, 8, 14, CAPACITY - 1};
        constexpr uint32_t K = 5;

        for (uint32_t i = 0; i < K; ++i)
        {
            PriceT p = IS_MIN ? static_cast<PriceT>(100 + i * 20)
                              : static_cast<PriceT>(500 - i * 20);
            auto [_, d] = make_val(50 + i);
            arr.set(SPARSE_SLOTS[i], p, std::move(d));
            ref[SPARSE_SLOTS[i]] = make_val(50 + i);
            ref[SPARSE_SLOTS[i]]->first = p;
        }
        verify();

        // Exact hits on every sparse slot
        for (uint32_t i = 0; i < K; ++i)
        {
            PriceT target = ref[SPARSE_SLOTS[i]]->first;
            auto [pos1, found1] = arr.template find<0>(target, Compare{});
            auto [pos2, found2] = arr.template find<0>(target);
            assert(found1 && pos1 == SPARSE_SLOTS[i]);
            assert(found2 && pos2 == SPARSE_SLOTS[i]);
        }

        // Misses: before first, between sparse slots, and past last
        PriceT before_first = IS_MIN ? PriceT{50} : PriceT{600};
        auto [b_pos, b_found] = arr.template find<0>(before_first, Compare{});
        assert(!b_found && b_pos == SPARSE_SLOTS[0]);
        assert((!arr.template find<0>(before_first).second));

        PriceT between_1_2 = IS_MIN ? PriceT{130} : PriceT{470};
        auto [m_pos, m_found] = arr.template find<0>(between_1_2, Compare{});
        assert(!m_found && m_pos == SPARSE_SLOTS[2]);
        assert((!arr.template find<0>(between_1_2).second));

        PriceT after_last = IS_MIN ? PriceT{999} : PriceT{10};
        auto [e_pos, e_found] = arr.template find<0>(after_last, Compare{});
        assert(!e_found && e_pos == SPARSE_SLOTS[K - 1] + 1);
        assert((!arr.template find<0>(after_last).second));

        arr.clear();
        clear_ref();
        verify();

        // Empty array lower_bound_or_find returns {0, false}
        auto [empty_pos, empty_found] = arr.template find<0>(PriceT{100}, Compare{});
        assert(!empty_found && empty_pos == 0);
    }

    // 3. scatter_from -> gather_to -> erase_mask across sparse 64-slot bucket
    {
        constexpr uint32_t N = 6;
        for (uint32_t i = 0; i < N; ++i)
        {
            auto [p, d] = make_val(200 + i);
            arr.insert_at(i, p, std::move(d));
        }

        MaskedArray<64, LevelData> bucket;
        alignas(64) uint32_t dst_slots[16]{0, 7, 8, 31, 32, 63};
        uint64_t slot_bits = 0;
        for (uint32_t i = 0; i < N; ++i)
            slot_bits |= (1ULL << dst_slots[i]);

        bucket.template scatter_from<1, 0>(arr, 0, N, _mm512_load_si512(dst_slots), slot_bits);
        assert(bucket.active_mask == slot_bits);

        for (uint32_t i = 0; i < N; ++i)
        {
            auto expected = make_val(200 + i).second;
            assert(eq_data(bucket.template get<0>(dst_slots[i]), expected));
            if constexpr (std::is_same_v<LevelData, TrackedOrderList>)
            {
                assert(arr.template get<1>(i).orders.empty());
            }
        }

        MaskedArray<CAPACITY, PriceT, LevelData> dst;
        constexpr uint32_t DST_OFFSET = 3;
        bucket.template gather_to<0, 1>(dst, DST_OFFSET, slot_bits);
        assert(dst.active_mask == (((1ULL << N) - 1) << DST_OFFSET));

        for (uint32_t i = 0; i < N; ++i)
        {
            auto expected = make_val(200 + i).second;
            assert(eq_data(dst.template get<1>(DST_OFFSET + i), expected));
        }

        bucket.erase_mask(slot_bits);
        assert(bucket.is_empty());
        if constexpr (std::is_same_v<LevelData, TrackedOrderList>)
        {
            for (uint32_t i = 0; i < N; ++i)
            {
                assert(bucket.template get<0>(dst_slots[i]).id == 0);
                assert(bucket.template get<0>(dst_slots[i]).orders.empty());
            }
        }

        arr.clear();
        verify();
    }

    // 4. 3,000 randomized sparse operations: set, erase, insert_at (occupied & gap), remove_at (occupied & gap), erase_mask
    for (uint32_t step = 0; step < 3000; ++step)
    {
        uint32_t op = rng() % 5;

        if (op == 0)
        {
            uint32_t slot = rng() % CAPACITY;
            auto [p, d] = make_val(1000 + step);
            arr.set(slot, p, std::move(d));
            ref[slot] = make_val(1000 + step);
        }
        else if (op == 1)
        {
            uint32_t slot = rng() % CAPACITY;
            arr.erase(slot);
            ref[slot].reset();
        }
        else if (op == 2)
        {
            uint32_t highest = arr.active_mask ? (63u - static_cast<uint32_t>(std::countl_zero(arr.active_mask))) : 0u;
            if (!arr.active_mask || highest < CAPACITY - 1)
            {
                uint32_t max_pos = arr.active_mask ? (highest + 1) : (CAPACITY - 1);
                uint32_t pos = rng() % (max_pos + 1);
                auto [p, d] = make_val(1000 + step);
                arr.insert_at(pos, p, std::move(d));
                for (uint32_t i = CAPACITY - 1; i > pos; --i)
                    ref[i] = std::move(ref[i - 1]);
                ref[pos] = make_val(1000 + step);
            }
        }
        else if (op == 3)
        {
            uint32_t pos = rng() % CAPACITY;
            arr.remove_at(pos);
            for (uint32_t i = pos; i + 1 < CAPACITY; ++i)
                ref[i] = std::move(ref[i + 1]);
            ref[CAPACITY - 1].reset();
        }
        else
        {
            uint64_t mask = rng();
            if constexpr (CAPACITY < 64)
                mask &= ((1ULL << CAPACITY) - 1);
            arr.erase_mask(mask);
            for (uint32_t i = 0; i < CAPACITY; ++i)
            {
                if ((mask >> i) & 1ULL)
                    ref[i].reset();
            }
        }
        verify();
    }

    arr.clear();
    clear_ref();
    verify();
    std::println("[PASS] {}", label);
}

void test_masked_array_general_suite()
{
    // 1. Move-only non-trivial type: insert_at, remove_at, scatter_from, gather_to, erase_mask
    assert(TrackedOrderList::live_objects == 0);
    {
        MaskedArray<16, uint64_t, TrackedOrderList> src;
        MaskedArray<64, TrackedOrderList> bucket;
        MaskedArray<16, uint64_t, TrackedOrderList> dst;

        // Every column slot is default-initialized (16 + 64 + 16 = 96 live instances)
        assert(TrackedOrderList::live_objects == 96);

        src.insert_at(0, 1000ULL, TrackedOrderList{1, {10, 11}});
        src.insert_at(1, 1005ULL, TrackedOrderList{2, {20, 21, 22}});
        src.insert_at(2, 1010ULL, TrackedOrderList{3, {30}});
        src.insert_at(1, 1002ULL, TrackedOrderList{4, {40, 41}});

        assert(src.count() == 4);
        assert(src.get<1>(1).id == 4 && src.get<1>(1).orders.size() == 2);
        assert(src.get<1>(2).id == 2 && src.get<1>(2).orders.size() == 3);

        // Scatter 2 levels (indices 1 and 2) into sparse bucket slots 5 and 19
        alignas(64) uint32_t slots[16]{5, 19};
        uint64_t slot_bits = (1ULL << 5) | (1ULL << 19);
        bucket.scatter_from<1, 0>(src, 1, 2, _mm512_load_si512(slots), slot_bits);

        assert(bucket.count() == 2);
        assert(bucket.get<0>(5).id == 4 && bucket.get<0>(5).orders.size() == 2);
        assert(bucket.get<0>(19).id == 2 && bucket.get<0>(19).orders.size() == 3);

        // Moved-from slots in src should have empty vectors
        assert(src.get<1>(1).orders.empty());
        assert(src.get<1>(2).orders.empty());

        // Gather from sparse bucket slots into dst at offset 1
        dst.insert_at(0, 999ULL, TrackedOrderList{9, {99}});
        bucket.gather_to<0, 1>(dst, 1, slot_bits);
        bucket.erase_mask(slot_bits);

        assert(bucket.is_empty());
        assert(bucket.get<0>(5).id == 0 && bucket.get<0>(5).orders.empty());
        assert(bucket.get<0>(19).id == 0 && bucket.get<0>(19).orders.empty());

        assert(dst.count() == 3);
        assert(dst.get<1>(0).id == 9);
        assert(dst.get<1>(1).id == 4 && dst.get<1>(1).orders.size() == 2);
        assert(dst.get<1>(2).id == 2 && dst.get<1>(2).orders.size() == 3);

        // remove_at shifts remaining elements and resets vacated tail slot
        dst.remove_at(1);
        assert(dst.count() == 2);
        assert(dst.get<1>(1).id == 2 && dst.get<1>(1).orders.size() == 3);
        assert(dst.get<1>(2).id == 0 && dst.get<1>(2).orders.empty());

        dst.clear();
        assert(dst.is_empty());
    }
    assert(TrackedOrderList::live_objects == 0);
    std::println("[PASS] test_masked_array_general_suite");
}

void test_masked_array_for_each()
{
    // 1. Mixed-width RegElem SIMD path (8B + 4B -> MAX_BATCH_LANES = 8 across 64 slots)
    {
        MaskedArray<64, uint64_t, uint32_t> arr;

        // Empty array invokes callback zero times
        size_t calls = 0;
        arr.for_each([&](uint32_t, uint64_t, uint32_t) { ++calls; });
        assert(calls == 0);

        // Populate sparse slots across all 8 batches (testing both low/high halves of 16-lane uint32_t ZMMs)
        constexpr uint32_t slots[] = {0, 3, 7, 8, 15, 16, 21, 31, 32, 39, 47, 48, 55, 63};
        for (uint32_t s : slots)
        {
            arr.set(s, 1000ULL + s, 10u * s);
        }
        // Erase a couple of slots to verify compressed holes
        arr.erase(7);
        arr.erase(32);

        struct Seen 
        { 
            uint32_t idx; 
            uint64_t id; 
            uint32_t qty; 
            constexpr bool operator==(const Seen &) const = default; 
        };

        std::vector<Seen> visited;
        arr.for_each([&](uint32_t idx, uint64_t id, uint32_t qty)
        {
            visited.push_back(Seen{idx, id, qty});
        });

        std::vector<Seen> expected;
        for (uint32_t s : slots)
        {
            if (s == 7 || s == 32)
                continue;
            expected.push_back(Seen{s, 1000ULL + s, 10u * s});
        }
        assert(visited == expected);

        // Early-exit bool return stops mid-batch (stop at idx == 21)
        visited.clear();
        arr.for_each([&](uint32_t idx, uint64_t id, uint32_t qty) -> bool
        {
            visited.push_back(Seen{idx, id, qty});
            return idx < 21;
        });
        assert((visited == std::vector<Seen>{
            {0, 1000, 0,},
            {3, 1003, 30},
            {8, 1008, 80},
            {15, 1015, 150},
            {16, 1016, 160},
            {21, 1021, 210},
        }));
    }

    // 2. Uniform 4B RegElem SIMD path (4B + 4B -> MAX_BATCH_LANES = 16 across 64 slots)
    {
        MaskedArray<64, uint32_t, uint32_t> arr;
        for (uint32_t s = 0; s < 64; s += 3)
        {
            arr.set(s, s + 1, (s + 1) * 100);
        }

        uint32_t count = 0;
        uint64_t sum_a = 0;
        uint64_t sum_b = 0;
        arr.for_each([&](uint32_t idx, uint32_t a, uint32_t b)
        {
            assert(a == idx + 1);
            assert(b == (idx + 1) * 100);
            ++count;
            sum_a += a;
            sum_b += b;
        });
        assert(count == 22);
        assert(sum_b == sum_a * 100);
    }

    // 3. Non-RegElem scalar fallback path (struct column) with full + early-exit iteration
    {
        struct SmallMeta
        {
            uint32_t account = 0;
            uint32_t tag     = 0;
        };

        MaskedArray<16, SmallMeta> arr;
        arr.set(2, SmallMeta{1, 10});
        arr.set(5, SmallMeta{2, 20});
        arr.set(11, SmallMeta{3, 30});
        arr.set(14, SmallMeta{4, 40});

        std::vector<uint32_t> seen_idx;
        arr.for_each([&](uint32_t idx, const SmallMeta &m) -> bool
        {
            seen_idx.push_back(idx);
            assert(m.tag == m.account * 10);
            return idx < 11;
        });
        assert((seen_idx == std::vector<uint32_t>{2, 5, 11}));
    }

    std::println("[PASS] test_masked_array_for_each");
}

void test_masked_array()
{
    test_masked_array_suite<24, uint64_t, QuoteData64, std::less<>>("MaskedArray<24, uint64_t, QuoteData64, std::less<>>");
    test_masked_array_suite<24, uint64_t, QuoteData64, std::greater<>>("MaskedArray<24, uint64_t, QuoteData64, std::greater<>>");
    test_masked_array_suite<32, uint32_t, QuoteData32, std::less<>>("MaskedArray<32, uint32_t, QuoteData32, std::less<>>");
    test_masked_array_suite<32, uint32_t, QuoteData32, std::greater<>>("MaskedArray<32, uint32_t, QuoteData32, std::greater<>>");
    test_masked_array_suite<64, uint64_t, QuoteData64, std::less<>>("MaskedArray<64, uint64_t, QuoteData64, std::less<>>");
    test_masked_array_suite<64, uint64_t, QuoteData64, std::greater<>>("MaskedArray<64, uint64_t, QuoteData64, std::greater<>>");
    test_masked_array_suite<24, uint64_t, LargeQuote24, std::less<>>("MaskedArray<24, uint64_t, LargeQuote24, std::less<>>");
    test_masked_array_suite<24, uint64_t, LargeQuote24, std::greater<>>("MaskedArray<24, uint64_t, LargeQuote24, std::greater<>>");

    assert(TrackedOrderList::live_objects == 0);
    test_masked_array_suite<24, uint64_t, TrackedOrderList, std::less<>>("MaskedArray<24, uint64_t, TrackedOrderList, std::less<>>");
    test_masked_array_suite<24, uint64_t, TrackedOrderList, std::greater<>>("MaskedArray<24, uint64_t, TrackedOrderList, std::greater<>>");
    test_masked_array_suite<64, uint64_t, TrackedOrderList, std::less<>>("MaskedArray<64, uint64_t, TrackedOrderList, std::less<>>");
    test_masked_array_suite<64, uint64_t, TrackedOrderList, std::greater<>>("MaskedArray<64, uint64_t, TrackedOrderList, std::greater<>>");
    assert(TrackedOrderList::live_objects == 0);
    
    test_masked_array_general_suite();

    test_masked_array_for_each();
}
