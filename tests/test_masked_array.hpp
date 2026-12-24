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
    static QuoteData32 make(uint32_t seed) noexcept { return {seed}; }
};

struct QuoteData64
{
    uint32_t qty;
    uint32_t order_count;
    bool operator==(const QuoteData64 &) const = default;
    static QuoteData64 make(uint32_t seed) noexcept { return {seed, 1 + (seed % 9)}; }
};

struct LargeQuote24
{
    uint64_t total_qty = 0;
    uint64_t implied_qty = 0;
    uint64_t order_count = 0;
    bool operator==(const LargeQuote24 &) const = default;
    static LargeQuote24 make(uint32_t seed) noexcept { return {seed, seed * 2, 1 + (seed % 5)}; }
    void mutate() noexcept { total_qty += 100; }
    bool is_mutated(uint32_t seed) const noexcept { return total_qty == seed + 100; }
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
    
    bool operator==(const TrackedOrderList &) const = default;

    static TrackedOrderList make(uint32_t seed)
    {
        return TrackedOrderList{static_cast<int>(seed), {seed, seed + 1, seed + 2}};
    }
    void mutate() { orders.push_back(999); }
    bool is_mutated(uint32_t) const noexcept { return !orders.empty() && orders.back() == 999; }
    bool is_default() const noexcept { return id == 0 && orders.empty(); }

};

template <bool USE_PTR, uint32_t CAPACITY, ColumnElem... ElemTs>
struct TestArrayHolder
{
    MaskedArray<CAPACITY, ElemTs...> arr{};
    auto &&get(this auto &&self) noexcept { return std::forward_like<decltype(self)>(self.arr); }
};

template <uint32_t CAPACITY, ColumnElem... ElemTs>
struct TestArrayHolder<true, CAPACITY, ElemTs...>
{
    MaskedArrayStorage<CAPACITY, ElemTs...> storage{};
    PtrMaskedArray<CAPACITY, ElemTs...> arr{storage};
    auto &&get(this auto &&self) noexcept { return std::forward_like<decltype(self)>(self.arr); }
};

template <uint32_t CAPACITY, typename PriceT, typename LevelData, typename Compare = std::less<>, bool USE_PTR = false>
void test_masked_array_suite(const char *label)
{
    TestArrayHolder<USE_PTR, CAPACITY, PriceT, LevelData> arr_holder;
    auto &arr = arr_holder.get();

    std::array<std::optional<std::pair<PriceT, LevelData>>, CAPACITY> ref{};
    std::mt19937_64 rng(12345);

    auto make_val = [](uint32_t seed) -> std::pair<PriceT, LevelData>
    {
        return {static_cast<PriceT>(1000 + seed), LevelData::make(seed)};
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
                if (!(arr.template get<1>(i) == ref[i]->second))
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
        arr.insert(5, p2, std::move(d2));
        for (uint32_t i = CAPACITY - 1; i > 5; --i)
            ref[i] = std::move(ref[i - 1]);
        ref[5] = make_val(3);
        verify();

        // Remove an EMPTY gap slot (pos 3, between 2 and 5; shifts 5->4 and 11->10)
        arr.remove(3);
        for (uint32_t i = 3; i + 1 < CAPACITY; ++i)
            ref[i] = std::move(ref[i + 1]);
        ref[CAPACITY - 1].reset();
        verify();

        // Remove an OCCUPIED slot (pos 4; shifts 10 -> 9)
        arr.remove(4);
        for (uint32_t i = 4; i + 1 < CAPACITY; ++i)
            ref[i] = std::move(ref[i + 1]);
        ref[CAPACITY - 1].reset();
        verify();

        // Verify get<1> returns mutable lvalue reference LevelData& for non-SIMD columns
        if constexpr (requires(LevelData &d) { d.mutate(); })
        {
            arr.set(4, PriceT{777}, make_val(7).second);
            arr.template get<1>(4).mutate();
            assert(arr.template get<1>(4).is_mutated(7));
        }

        arr.clear();
        clear_ref();
        verify();
    }

    // 2. Sparse lower_bound_or_find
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
            assert(found1 && pos1 == SPARSE_SLOTS[i]);
        }

        // Misses: before first, between sparse slots, and past last
        PriceT before_first = IS_MIN ? PriceT{50} : PriceT{600};
        auto [b_pos, b_found] = arr.template find<0>(before_first, Compare{});
        assert(!b_found && b_pos == SPARSE_SLOTS[0]);

        PriceT between_1_2 = IS_MIN ? PriceT{130} : PriceT{470};
        auto [m_pos, m_found] = arr.template find<0>(between_1_2, Compare{});
        assert(!m_found && m_pos == SPARSE_SLOTS[2]);

        PriceT after_last = IS_MIN ? PriceT{999} : PriceT{10};
        auto [e_pos, e_found] = arr.template find<0>(after_last, Compare{});
        assert(!e_found && e_pos == SPARSE_SLOTS[K - 1] + 1);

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
            arr.insert(i, p, std::move(d));
        }

        TestArrayHolder<USE_PTR, 64, LevelData> bucket_holder;
        auto &bucket = bucket_holder.get();

        alignas(64) uint32_t dst_slots[16]{0, 7, 8, 31, 32, 63};
        uint64_t slot_bits = 0;
        for (uint32_t i = 0; i < N; ++i)
            slot_bits |= (1ULL << dst_slots[i]);

        arr.template scatter_to<1>(bucket, 0, N, _mm512_load_si512(dst_slots), slot_bits);
        assert(bucket.active_mask == slot_bits);

        for (uint32_t i = 0; i < N; ++i)
        {
            auto expected = make_val(200 + i).second;
            assert(bucket.template get<0>(dst_slots[i]) == expected);
            if constexpr (requires(const LevelData &d) { d.is_moved_from(); })
                assert(arr.template get<1>(i).is_moved_from());
        }

        TestArrayHolder<USE_PTR, CAPACITY, PriceT, LevelData> dst_holder;
        auto &dst = dst_holder.get();

        constexpr uint32_t DST_OFFSET = 3;
        dst.gather_lanes(DST_OFFSET, slot_bits, Overloaded{
            [&]<size_t Col>(__m512i vslots_u8, uint32_t lane_mask) -> __m512i
            {
                if constexpr (Col == 0)
                {
                    using PTr = RegTraits<PriceT>;
                    return PTr::add(PTr::set(PriceT{5000}), PTr::cvtepu8(vslots_u8));
                }
                else
                {
                    using DTr   = RegTraits<LevelData>;
                    __m512i idx = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(vslots_u8));
                    return DTr::gather_u32_idx(lane_mask, idx, bucket.template column<0>().regs);
                }
            },
            [&]<size_t Col>(uint32_t slot)
            {
                if constexpr (Col == 0)
                    return static_cast<PriceT>(5000 + slot);
                else
                    return std::move(bucket.template column<0>().get(slot));
            }
        });
        assert(dst.active_mask == (((1ULL << N) - 1) << DST_OFFSET));

        for (uint32_t i = 0; i < N; ++i)
        {
            assert(dst.template get<0>(DST_OFFSET + i) == static_cast<PriceT>(5000 + dst_slots[i]));
            auto expected = make_val(200 + i).second;
            assert(dst.template get<1>(DST_OFFSET + i) == expected);
        }

        bucket.erase_mask(slot_bits);
        assert(bucket.is_empty());
        if constexpr (requires(const LevelData &d) { d.is_default(); })
        {
            for (uint32_t i = 0; i < N; ++i)
                assert(bucket.template get<0>(dst_slots[i]).is_default());
        }

        arr.clear();
        verify();
    }

    // 4. 3,000 randomized sparse operations: set, erase, insert (occupied & gap), remove (occupied & gap), erase_mask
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
                arr.insert(pos, p, std::move(d));
                for (uint32_t i = CAPACITY - 1; i > pos; --i)
                    ref[i] = std::move(ref[i - 1]);
                ref[pos] = make_val(1000 + step);
            }
        }
        else if (op == 3)
        {
            uint32_t pos = rng() % CAPACITY;
            arr.remove(pos);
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
    std::println("[PASS] {} (USE_PTR={})", label, USE_PTR);
}

template <bool USE_PTR = false>
void test_masked_array_general_suite()
{
    static_assert(sizeof(OffsetMaskedArray<16, 64, uint64_t, TrackedOrderList>) == 8);
    static_assert(sizeof(PtrMaskedArray<16, uint64_t, TrackedOrderList>) == 16);
    static_assert(sizeof(ExternalMaskedArray<16, 64, uint64_t, TrackedOrderList>) == 8);
    static_assert(sizeof(ExternalMaskedArray<16, 0, uint64_t, TrackedOrderList>) == 16);


    assert(TrackedOrderList::live_objects == 0);
    {
        TestArrayHolder<USE_PTR, 16, uint64_t, TrackedOrderList> src_h;
        TestArrayHolder<USE_PTR, 64, TrackedOrderList> bucket_h;
        TestArrayHolder<USE_PTR, 16, uint64_t, TrackedOrderList> dst_h;
        auto &src = src_h.get();
        auto &bucket = bucket_h.get();
        auto &dst = dst_h.get();

        // Every column slot is default-initialized (16 + 64 + 16 = 96 live instances)
        assert(TrackedOrderList::live_objects == 96);

        src.insert(0, 1000ULL, TrackedOrderList{1, {10, 11}});
        src.insert(1, 1005ULL, TrackedOrderList{2, {20, 21, 22}});
        src.insert(2, 1010ULL, TrackedOrderList{3, {30}});
        src.insert(1, 1002ULL, TrackedOrderList{4, {40, 41}});

        assert(src.count() == 4);
        assert(src.template get<1>(1).id == 4 && src.template get<1>(1).orders.size() == 2);
        assert(src.template get<1>(2).id == 2 && src.template get<1>(2).orders.size() == 3);

        // Scatter 2 levels (indices 1 and 2) into sparse bucket slots 5 and 19
        alignas(64) uint32_t slots[16]{5, 19};
        uint64_t slot_bits = (1ULL << 5) | (1ULL << 19);
        src.template scatter_to<1>(bucket, 1, 2, _mm512_load_si512(slots), slot_bits);

        assert(bucket.count() == 2);
        assert(bucket.template get<0>(5).id == 4 && bucket.template get<0>(5).orders.size() == 2);
        assert(bucket.template get<0>(19).id == 2 && bucket.template get<0>(19).orders.size() == 3);

        // Moved-from slots in src should have empty vectors
        assert(src.template get<1>(1).orders.empty());
        assert(src.template get<1>(2).orders.empty());

        // Gather from sparse bucket slots into dst at offset 1
        dst.insert(0, 999ULL, TrackedOrderList{9, {99}});
        dst.gather_lanes(1, slot_bits, Overloaded
        {
            [&]<size_t Col>(__m512i vslots_u8, uint32_t) -> __m512i
            {
                using PTr = RegTraits<uint64_t>;
                return PTr::add(PTr::set(2000ULL), PTr::cvtepu8(vslots_u8));
            },
            [&]<size_t Col>(uint32_t slot)
            {
                if constexpr (Col == 0)
                    return 2000ULL + slot;
                else
                    return std::move(bucket.template column<0>().get(slot));
            }
        });

        bucket.erase_mask(slot_bits);

        assert(bucket.is_empty());
        assert(bucket.template get<0>(5).id == 0 && bucket.template get<0>(5).orders.empty());
        assert(bucket.template get<0>(19).id == 0 && bucket.template get<0>(19).orders.empty());

        assert(dst.count() == 3);
        assert(dst.template get<0>(1) == 2005ULL);
        assert(dst.template get<0>(2) == 2019ULL);
        assert(dst.template get<1>(0).id == 9);

        // remove shifts remaining elements and resets vacated tail slot
        dst.remove(1);
        assert(dst.count() == 2);
        assert(dst.template get<1>(1).id == 2 && dst.template get<1>(1).orders.size() == 3);
        assert(dst.template get<1>(2).id == 0 && dst.template get<1>(2).orders.empty());

        dst.clear();
        assert(dst.is_empty());
    }
    assert(TrackedOrderList::live_objects == 0);
    std::println("[PASS] test_masked_array_general_suite (USE_PTR={})", USE_PTR);
}

template <bool USE_PTR = false>
void test_masked_array_for_each()
{
    // 1. Mixed-width RegElem SIMD path (8B + 4B -> MAX_BATCH_LANES = 8 across 64 slots)
    {
        TestArrayHolder<USE_PTR, 64, uint64_t, uint32_t> arr_h;
        auto &arr = arr_h.get();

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
            {0, 1000, 0},
            {3, 1003, 30},
            {8, 1008, 80},
            {15, 1015, 150},
            {16, 1016, 160},
            {21, 1021, 210},
        }));
    }

    // 2. Uniform 4B RegElem SIMD path (4B + 4B -> MAX_BATCH_LANES = 16 across 64 slots)
    {
        TestArrayHolder<USE_PTR, 64, uint32_t, uint32_t> arr_h;
        auto &arr = arr_h.get();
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

        TestArrayHolder<USE_PTR, 16, SmallMeta> arr_h;
        auto &arr = arr_h.get();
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

    std::println("[PASS] test_masked_array_for_each (USE_PTR={})", USE_PTR);
}

template <bool USE_PTR = false>
void test_masked_array_gather_and_self_compact()
{
    // 1. Multi-column SIMD gather_to (src -> dst) and self-gather compaction (arr -> arr)
    {
        TestArrayHolder<USE_PTR, 64, uint64_t, uint32_t> src_h;
        TestArrayHolder<USE_PTR, 64, uint64_t, uint32_t> dst_h;
        auto &src = src_h.get();
        auto &dst = dst_h.get();

        // Sparse slots across all 8 registers of 64-slot chunk
        constexpr uint32_t sparse[] = {0, 1, 7, 15, 31, 47, 63};
        for (uint32_t i = 0; i < 7; ++i)
            src.set(sparse[i], 100ULL + i, 10u + i);

        // Cross-array sparse gather_to at dst_offset = 4
        uint64_t cross_moved = src.gather_to(dst, 4, src.active_mask);
        assert(cross_moved == (_bzhi_u64(UINT64_MAX, 7) << 4));
        assert(dst.active_mask == cross_moved);
        for (uint32_t i = 0; i < 7; ++i)
        {
            assert(dst.template get<0>(4 + i) == 100ULL + i);
            assert(dst.template get<1>(4 + i) == 10u + i);
        }

        // In-place self-gather compaction to slot 0 (skips unchanged prefix {0, 1}, moves 5 tail items to {2..6})
        uint64_t self_moved = src.gather_to(src, 0, src.active_mask);
        assert(self_moved == (_bzhi_u64(UINT64_MAX, 5) << 2));
        assert(src.active_mask == _bzhi_u64(UINT64_MAX, 7));
        for (uint32_t i = 0; i < 7; ++i)
        {
            assert(src.template get<0>(i) == 100ULL + i);
            assert(src.template get<1>(i) == 10u + i);
        }

        // Second self-gather when already densely packed (moved == 0 -> returns 0)
        uint64_t noop_moved = src.gather_to(src, 0, src.active_mask);
        assert(noop_moved == 0ULL);
        assert(src.active_mask == _bzhi_u64(UINT64_MAX, 7));
        for (uint32_t i = 0; i < 7; ++i)
        {
            assert(src.template get<0>(i) == 100ULL + i);
            assert(src.template get<1>(i) == 10u + i);
        }

        // Cross-array dense-source fast-path gather_to ((src_mask & (src_mask + 1)) == 0)
        dst.clear();
        uint64_t dense_moved = src.gather_to(dst, 2, src.active_mask);
        assert(dense_moved == (_bzhi_u64(UINT64_MAX, 7) << 2));
        assert(dst.active_mask == dense_moved);
        for (uint32_t i = 0; i < 7; ++i)
        {
            assert(dst.template get<0>(2 + i) == 100ULL + i);
            assert(dst.template get<1>(2 + i) == 10u + i);
        }
    }

    // 2. Non-zero dst_offset self-gather with subset take_mask (preserves unselected live elements)
    {
        TestArrayHolder<USE_PTR, 16, uint64_t, TrackedOrderList> arr_h;
        auto &arr = arr_h.get();

        // Unselected live elements at slots 0 and 1
        arr.set(0, 10ULL, TrackedOrderList{10, {1}});
        arr.set(1, 11ULL, TrackedOrderList{11, {2}});

        // Subset take_mask at dst_offset = 2 with dense prefix {2, 3} and sparse tail {6, 9}
        arr.set(2, 20ULL, TrackedOrderList{20, {20, 21}});
        arr.set(3, 21ULL, TrackedOrderList{21, {22}});
        arr.set(6, 22ULL, TrackedOrderList{22, {23, 24, 25}});
        arr.set(9, 23ULL, TrackedOrderList{23, {26}});

        uint64_t subset       = (1ULL << 2) | (1ULL << 3) | (1ULL << 6) | (1ULL << 9);
        uint64_t subset_moved = arr.gather_to(arr, 2, subset);

        // Slots {2, 3} stayed; 2 items {6, 9} moved to {4, 5}
        assert(subset_moved == (_bzhi_u64(UINT64_MAX, 2) << 4));
        assert(arr.active_mask == _bzhi_u64(UINT64_MAX, 6));
        assert(arr.template get<0>(0) == 10ULL && arr.template get<1>(0).id == 10);
        assert(arr.template get<0>(1) == 11ULL && arr.template get<1>(1).id == 11);
        assert(arr.template get<0>(2) == 20ULL && arr.template get<1>(2).id == 20);
        assert(arr.template get<0>(3) == 21ULL && arr.template get<1>(3).id == 21);
        assert(arr.template get<0>(4) == 22ULL && arr.template get<1>(4) == (TrackedOrderList{22, {23, 24, 25}}));
        assert(arr.template get<0>(5) == 23ULL && arr.template get<1>(5) == (TrackedOrderList{23, {26}}));

        // Cross-array dense-source fast-path with non-SIMD TrackedOrderList
        TestArrayHolder<USE_PTR, 16, uint64_t, TrackedOrderList> dst_h;
        auto &dst = dst_h.get();
        uint64_t dense_moved = arr.gather_to(dst, 1, _bzhi_u64(UINT64_MAX, 4));
        assert(dense_moved == (_bzhi_u64(UINT64_MAX, 4) << 1));
        assert(dst.active_mask == dense_moved);
        assert(dst.template get<0>(1) == 10ULL && dst.template get<1>(1).id == 10);
        assert(dst.template get<0>(2) == 11ULL && dst.template get<1>(2).id == 11);
        assert(dst.template get<0>(3) == 20ULL && dst.template get<1>(3).id == 20);
        assert(dst.template get<0>(4) == 21ULL && dst.template get<1>(4).id == 21);

        arr.clear();
        dst.clear();
    }
    assert(TrackedOrderList::live_objects == 0);

    // 3. Full 16-lane compact-source gather_to (uint32_t, src_mask = 0xFFFF -> 1 full ZMM)
    {
        TestArrayHolder<USE_PTR, 64, uint32_t> src_h;
        TestArrayHolder<USE_PTR, 64, uint32_t> dst_h;
        auto &src = src_h.get();
        auto &dst = dst_h.get();

        for (uint32_t i = 0; i < 16; ++i)
            src.set(i, 500u + i);

        uint64_t moved = src.gather_to(dst, 8, src.active_mask);
        assert(moved == (_bzhi_u64(UINT64_MAX, 16) << 8));
        assert(dst.active_mask == moved);
        for (uint32_t i = 0; i < 16; ++i)
            assert(dst.template get<0>(8 + i) == 500u + i);
    }


    std::println("[PASS] test_masked_array_gather_and_self_compact (USE_PTR={})", USE_PTR);
}

template <bool USE_PTR = false>
void test_masked_array_scatter()
{
    // 1. Multi-column SIMD scatter_to (src[src_offset ..] -> sparse dst slots)
    {
        TestArrayHolder<USE_PTR, 16, uint64_t, uint32_t> src_h;
        TestArrayHolder<USE_PTR, 64, uint64_t, uint32_t> dst_h;
        auto &src = src_h.get();
        auto &dst = dst_h.get();

        for (uint32_t i = 0; i < 10; ++i)
            src.set(i, 1000ULL + i, 50u + i);

        // Pre-populate an unrelated active slot in dst to verify active_mask |= slot_bits preserves it
        dst.set(2, 9999ULL, 999u);

        constexpr uint32_t SRC_OFFSET = 3;
        constexpr uint32_t COUNT      = 6;
        alignas(64) uint32_t target_slots[16]{0, 7, 8, 19, 32, 63};
        uint64_t slot_bits = 0;
        for (uint32_t i = 0; i < COUNT; ++i)
            slot_bits |= (1ULL << target_slots[i]);

        src.scatter_to(dst, SRC_OFFSET, COUNT, _mm512_load_si512(target_slots), slot_bits);
        assert(dst.active_mask == (slot_bits | (1ULL << 2)));
        assert(dst.template get<0>(2) == 9999ULL && dst.template get<1>(2) == 999u);

        for (uint32_t i = 0; i < COUNT; ++i)
        {
            assert(dst.template get<0>(target_slots[i]) == 1000ULL + SRC_OFFSET + i);
            assert(dst.template get<1>(target_slots[i]) == 50u + SRC_OFFSET + i);
        }
    }

    // 2. Direct scatter_lanes with mixed SIMD + computed columns
    {
        TestArrayHolder<USE_PTR, 64, uint64_t, uint32_t> dst_h;
        auto &dst = dst_h.get();

        constexpr uint32_t COUNT = 4;
        alignas(64) uint32_t target_slots[16]{1, 14, 29, 55};
        uint64_t slot_bits = 0;
        for (uint32_t i = 0; i < COUNT; ++i)
            slot_bits |= (1ULL << target_slots[i]);

        __m512i vidx32 = _mm512_load_si512(target_slots);
        dst.scatter_lanes(COUNT, vidx32, slot_bits, Overloaded{
            [&]<size_t Col>(std::true_type, uint32_t) -> __m512i
            {
                if constexpr (Col == 0)
                    return _mm512_add_epi64(_mm512_set1_epi64(7000ULL), _mm512_cvtepu32_epi64(_mm512_castsi512_si256(vidx32)));
                else
                    return _mm512_mullo_epi32(vidx32, _mm512_set1_epi32(10));
            },
            [&]<size_t Col>(uint32_t i)
            {
                if constexpr (Col == 0)
                    return 7000ULL + target_slots[i];
                else
                    return target_slots[i] * 10u;
            }
        });

        assert(dst.active_mask == slot_bits);
        for (uint32_t i = 0; i < COUNT; ++i)
        {
            assert(dst.template get<0>(target_slots[i]) == 7000ULL + target_slots[i]);
            assert(dst.template get<1>(target_slots[i]) == target_slots[i] * 10u);
        }
    }

    // 3. Multi-column scatter_to with non-SIMD move-only TrackedOrderList (leak & move verification)
    {
        TestArrayHolder<USE_PTR, 16, uint64_t, TrackedOrderList> src_h;
        TestArrayHolder<USE_PTR, 64, uint64_t, TrackedOrderList> dst_h;
        auto &src = src_h.get();
        auto &dst = dst_h.get();

        src.set(0, 10ULL, TrackedOrderList{1, {10, 11}});
        src.set(1, 20ULL, TrackedOrderList{2, {20, 21, 22}});
        src.set(2, 30ULL, TrackedOrderList{3, {30}});

        alignas(64) uint32_t target_slots[16]{4, 18, 45};
        uint64_t slot_bits = (1ULL << 4) | (1ULL << 18) | (1ULL << 45);

        src.scatter_to(dst, 0, 3, _mm512_load_si512(target_slots), slot_bits);
        assert(dst.active_mask == slot_bits);
        assert(dst.template get<0>(4) == 10ULL && dst.template get<1>(4) == (TrackedOrderList{1, {10, 11}}));
        assert(dst.template get<0>(18) == 20ULL && dst.template get<1>(18) == (TrackedOrderList{2, {20, 21, 22}}));
        assert(dst.template get<0>(45) == 30ULL && dst.template get<1>(45) == (TrackedOrderList{3, {30}}));

        // Source non-SIMD elements were moved from
        assert(src.template get<1>(0).orders.empty());
        assert(src.template get<1>(1).orders.empty());
        assert(src.template get<1>(2).orders.empty());
    }

    assert(TrackedOrderList::live_objects == 0);
    std::println("[PASS] test_masked_array_scatter (USE_PTR={})", USE_PTR);
}

void test_masked_array()
{
    auto check_no_leaks = []() { assert(TrackedOrderList::live_objects == 0); };

    template for (constexpr bool USE_PTR : {false, true})
    {
        test_masked_array_suite<24, uint64_t, QuoteData64, std::less<>, USE_PTR>("MaskedArray<24, uint64_t, QuoteData64, std::less<>>");
        test_masked_array_suite<24, uint64_t, QuoteData64, std::greater<>, USE_PTR>("MaskedArray<24, uint64_t, QuoteData64, std::greater<>>");
        test_masked_array_suite<32, uint32_t, QuoteData32, std::less<>, USE_PTR>("MaskedArray<32, uint32_t, QuoteData32, std::less<>>");
        test_masked_array_suite<32, uint32_t, QuoteData32, std::greater<>, USE_PTR>("MaskedArray<32, uint32_t, QuoteData32, std::greater<>>");
        test_masked_array_suite<64, uint64_t, QuoteData64, std::less<>, USE_PTR>("MaskedArray<64, uint64_t, QuoteData64, std::less<>>");
        test_masked_array_suite<64, uint64_t, QuoteData64, std::greater<>, USE_PTR>("MaskedArray<64, uint64_t, QuoteData64, std::greater<>>");
        test_masked_array_suite<24, uint64_t, LargeQuote24, std::less<>, USE_PTR>("MaskedArray<24, uint64_t, LargeQuote24, std::less<>>");
        test_masked_array_suite<24, uint64_t, LargeQuote24, std::greater<>, USE_PTR>("MaskedArray<24, uint64_t, LargeQuote24, std::greater<>>");

        check_no_leaks();
        test_masked_array_suite<24, uint64_t, TrackedOrderList, std::less<>, USE_PTR>("MaskedArray<24, uint64_t, TrackedOrderList, std::less<>>");
        test_masked_array_suite<24, uint64_t, TrackedOrderList, std::greater<>, USE_PTR>("MaskedArray<24, uint64_t, TrackedOrderList, std::greater<>>");
        test_masked_array_suite<64, uint64_t, TrackedOrderList, std::less<>, USE_PTR>("MaskedArray<64, uint64_t, TrackedOrderList, std::less<>>");
        test_masked_array_suite<64, uint64_t, TrackedOrderList, std::greater<>, USE_PTR>("MaskedArray<64, uint64_t, TrackedOrderList, std::greater<>>");
        check_no_leaks();

        test_masked_array_general_suite<USE_PTR>();
        test_masked_array_gather_and_self_compact<USE_PTR>();
        test_masked_array_scatter<USE_PTR>();
        test_masked_array_for_each<USE_PTR>();
    }
}

