#pragma once

#include <cassert>
#include <map>
#include <random>
#include <vector>
#include <optional>
#include <print>
#include "../masked_array.hpp"

namespace test_ma
{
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
    static_assert(CAPACITY >= 5 && CAPACITY <= 64);

    TestArrayHolder<USE_PTR, CAPACITY, PriceT, LevelData> arr_holder;
    auto &arr = arr_holder.get();

    std::array<std::optional<std::pair<PriceT, LevelData>>, CAPACITY> ref{};
    std::mt19937_64 rng(12345);

    auto make_val = [](uint32_t seed) -> std::pair<PriceT, LevelData>
    {
        return {static_cast<PriceT>(10 + (seed % 200)), LevelData::make(seed)};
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
            std::println("FAIL [{}] mask got={:#x} expected={:#x}", label, arr.active_mask, expected_mask);
            assert(false);
        }
        assert(arr.count() == static_cast<uint32_t>(std::popcount(expected_mask)));
        assert(arr.is_empty() == (expected_mask == 0));
    };

    // 1. Deterministic sparse shifts: bit 0 gap, cross-register shifts, empty-slot remove
    {
        constexpr uint32_t S0      = (CAPACITY >= 16) ? 2 : 0;
        constexpr uint32_t S1      = (CAPACITY >= 16) ? 10 : (CAPACITY - 2);
        constexpr uint32_t INS_POS = (CAPACITY >= 16) ? 5 : 2;
        constexpr uint32_t REM_GAP = (CAPACITY >= 16) ? 3 : 1;
        constexpr uint32_t REM_OCC = (CAPACITY >= 16) ? 4 : 2;

        auto [p0, d0] = make_val(1);
        arr.set(S0, p0, std::move(d0));
        ref[S0] = make_val(1);

        auto [p1, d1] = make_val(2);
        arr.set(S1, p1, std::move(d1));
        ref[S1] = make_val(2);
        verify();

        // Insert at INS_POS (shifts S1 -> S1 + 1, crossing ZMM boundary when CAPACITY >= 16)
        auto [p2, d2] = make_val(3);
        arr.insert(INS_POS, p2, std::move(d2));
        for (uint32_t i = CAPACITY - 1; i > INS_POS; --i)
            ref[i] = std::move(ref[i - 1]);
        ref[INS_POS] = make_val(3);
        verify();

        // Remove an EMPTY gap slot (REM_GAP)
        arr.remove(REM_GAP);
        for (uint32_t i = REM_GAP; i + 1 < CAPACITY; ++i)
            ref[i] = std::move(ref[i + 1]);
        ref[CAPACITY - 1].reset();
        verify();

        // Remove an OCCUPIED slot (REM_OCC)
        arr.remove(REM_OCC);
        for (uint32_t i = REM_OCC; i + 1 < CAPACITY; ++i)
            ref[i] = std::move(ref[i + 1]);
        ref[CAPACITY - 1].reset();
        verify();

        // Verify get<1> returns mutable lvalue reference LevelData& for non-SIMD columns
        if constexpr (requires(LevelData &d) { d.mutate(); })
        {
            arr.set(REM_OCC, PriceT{77}, make_val(7).second);
            arr.template get<1>(REM_OCC).mutate();
            assert(arr.template get<1>(REM_OCC).is_mutated(7));
        }

        arr.clear();
        clear_ref();
        verify();
    }

    // 2. Sparse find (lower_bound / upper_bound)
    {
        constexpr bool IS_MIN = Compare{}(PriceT{0}, PriceT{1});
        constexpr auto SPARSE_SLOTS = []() constexpr {
            if constexpr (CAPACITY >= 16)
                return std::array<uint32_t, 5>{1, 5, 8, 14, CAPACITY - 1};
            else
                return std::array<uint32_t, 5>{0, 1, 2, 3, CAPACITY - 1};
        }();
        constexpr uint32_t K = SPARSE_SLOTS.size();

        for (uint32_t i = 0; i < K; ++i)
        {
            PriceT p = IS_MIN ? static_cast<PriceT>(10 + i * 20)
                              : static_cast<PriceT>(200 - i * 20);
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
        PriceT before_first = IS_MIN ? PriceT{5} : PriceT{250};
        auto [b_pos, b_found] = arr.template find<0>(before_first, Compare{});
        assert(!b_found && b_pos == SPARSE_SLOTS[0]);

        PriceT between_1_2 = IS_MIN ? PriceT{40} : PriceT{170};
        auto [m_pos, m_found] = arr.template find<0>(between_1_2, Compare{});
        assert(!m_found && m_pos == SPARSE_SLOTS[2]);

        PriceT after_last = IS_MIN ? PriceT{250} : PriceT{5};
        auto [e_pos, e_found] = arr.template find<0>(after_last, Compare{});
        assert(!e_found && e_pos == SPARSE_SLOTS[K - 1] + 1);

        arr.clear();
        clear_ref();
        verify();

        // Empty array find returns {0, false}


        auto [empty_pos, empty_found] = arr.template find<0>(PriceT{100}, Compare{});
        assert(!empty_found && empty_pos == 0);
    }

    // Range remove(pos, len): dense prefix, cross-register range, sparse gaps, len == 0/1, and full clear
    {
        arr.clear();
        clear_ref();

        for (uint32_t i = 0; i < CAPACITY; ++i)
        {
            auto [p, d] = make_val(500 + i);
            arr.append(p, std::move(d));
            ref[i] = make_val(500 + i);
        }
        verify();

        // len == 0 no-op
        arr.remove(1, 0);
        verify();

        // len == 1 single-element delegation
        arr.remove(1, 1);
        for (uint32_t i = 1; i + 1 < CAPACITY; ++i)
            ref[i] = std::move(ref[i + 1]);
        ref[CAPACITY - 1].reset();
        verify();

        // Cross-register range removal with non-zero lane offset (when CAPACITY >= 24)
        if constexpr (CAPACITY >= 24)
        {
            constexpr uint32_t POS = 5;
            constexpr uint32_t LEN = 13;
            uint32_t cur_cnt = arr.count();
            arr.remove(POS, LEN);
            for (uint32_t i = POS; i + LEN < cur_cnt; ++i)
                ref[i] = std::move(ref[i + LEN]);
            for (uint32_t i = cur_cnt - LEN; i < cur_cnt; ++i)
                ref[i].reset();
            verify();
        }

        // Prefix removal from index 0
        uint32_t pref_len = std::min<uint32_t>(3, arr.count() - 1);
        uint32_t cur_cnt  = arr.count();
        arr.remove(0, pref_len);
        for (uint32_t i = 0; i + pref_len < cur_cnt; ++i)
            ref[i] = std::move(ref[i + pref_len]);
        for (uint32_t i = cur_cnt - pref_len; i < cur_cnt; ++i)
            ref[i].reset();
        verify();

        // Full drain (pos == 0, len == count)
        arr.remove(0, arr.count());
        clear_ref();
        verify();
    }

    // 3. scatter_to -> gather_lanes -> erase_mask across sparse 64-slot bucket
    {
        constexpr uint32_t N = std::min<uint32_t>(CAPACITY, 6);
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
        arr.template scatter_to<1>(bucket, 0, N, _mm512_load_si512(dst_slots));

        assert(bucket.active_mask == slot_bits);

        for (uint32_t i = 0; i < N; ++i)
        {
            auto expected = make_val(200 + i).second;
            assert(bucket.template get<0>(dst_slots[i]) == expected);
        }

        TestArrayHolder<USE_PTR, CAPACITY, PriceT, LevelData> dst_holder;
        auto &dst = dst_holder.get();

        constexpr uint32_t DST_OFFSET = (CAPACITY >= 10) ? 3 : 0;
        static_assert(DST_OFFSET + N <= CAPACITY);

        bucket.template gather_to<1, 0>(dst, DST_OFFSET, slot_bits, Overloaded
        {
            [&](__m512i vslots_u8, uint64_t) -> __m512i
            {
                using PTr = RegTraits<PriceT>;
                return PTr::add(PTr::set(PriceT{100}), PTr::cvtepu8(vslots_u8));
            },
            [&](uint32_t slot) -> PriceT
            {
                return static_cast<PriceT>(100 + slot);
            }
        });
        assert(dst.active_mask == (((1ULL << N) - 1) << DST_OFFSET));

        for (uint32_t i = 0; i < N; ++i)
        {
            assert(dst.template get<0>(DST_OFFSET + i) == static_cast<PriceT>(100 + dst_slots[i]));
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

        // 3a. expand_to (strictly increasing slots crossing 31/32 boundary) across all column types
        {
            arr.clear();
            for (uint32_t i = 0; i < N; ++i)
            {
                auto [p, d] = make_val(200 + i);
                arr.insert(i, p, std::move(d));
            }
            TestArrayHolder<USE_PTR, 64, PriceT, LevelData> exp_holder;
            auto &exp_dst = exp_holder.get();

            alignas(64) uint32_t sorted_slots[16]{0, 7, 8, 31, 32, 63};
            arr.expand_to(exp_dst, 0, N, _mm512_load_si512(sorted_slots));
            assert(exp_dst.active_mask == slot_bits);

            for (uint32_t i = 0; i < N; ++i)
            {
                auto [exp_p, exp_d] = make_val(200 + i);
                assert(exp_dst.template get<0>(sorted_slots[i]) == exp_p);
                assert(exp_dst.template get<1>(sorted_slots[i]) == exp_d);
            }
        }
        arr.clear();
        verify();
    }

        // 3b. gather_to (contiguous prefix + non-contiguous across NUM_REGS=1..8) + self-compact + for_each + update
    {
        constexpr uint32_t M = std::min<uint32_t>(CAPACITY, 12);
        for (uint32_t i = 0; i < M; ++i)
        {
            auto [p, d] = make_val(300 + i);
            arr.append(p, std::move(d));
        }

        TestArrayHolder<USE_PTR, CAPACITY, PriceT, LevelData> dst_holder;
        auto &dst = dst_holder.get();

        // Contiguous prefix fast path
        constexpr uint32_t CONTIG_CNT = std::min<uint32_t>(M - 1, 5);
        constexpr uint32_t CONTIG_OFF = (CAPACITY >= 8) ? 2 : 0;
        static_assert(CONTIG_OFF + CONTIG_CNT <= CAPACITY);

        uint64_t contig_mask = (1ULL << CONTIG_CNT) - 1;
        uint64_t written     = arr.gather_to(dst, CONTIG_OFF, contig_mask);
        assert(written == (contig_mask << CONTIG_OFF));
        for (uint32_t i = 0; i < CONTIG_CNT; ++i)
        {
            assert(dst.template get<0>(CONTIG_OFF + i) == make_val(300 + i).first);
            assert(dst.template get<1>(CONTIG_OFF + i) == make_val(300 + i).second);
        }

        // Re-populate arr and clear dst before non-contiguous gather_to
        dst.clear();
        arr.clear();
        for (uint32_t i = 0; i < M; ++i)
        {
            auto [p, d] = make_val(300 + i);
            arr.append(p, std::move(d));
        }

        uint64_t sparse_take = (1ULL << 0) | (1ULL << 2) | (1ULL << (M - 2)) | (1ULL << (M - 1));
        uint32_t take_cnt    = static_cast<uint32_t>(std::popcount(sparse_take));
        arr.gather_to(dst, 1, sparse_take);
        assert(dst.count() == take_cnt);
        {
            uint32_t out_i = 0;
            for (uint32_t s : BitRange{sparse_take})
            {
                assert(dst.template get<0>(1 + out_i) == make_val(300 + s).first);
                assert(dst.template get<1>(1 + out_i) == make_val(300 + s).second);
                ++out_i;
            }
        }

        // Re-populate arr before self-compaction
        arr.clear();
        for (uint32_t i = 0; i < M; ++i)
        {
            auto [p, d] = make_val(300 + i);
            arr.append(p, std::move(d));
        }

        uint64_t self_mask = (1ULL << 1) | (1ULL << 2) | (1ULL << (M - 1));
        auto exp_1         = arr.template get<0>(1);
        auto exp_2         = arr.template get<0>(2);
        auto exp_end       = arr.template get<0>(M - 1);
        arr.gather_to(arr, 1, self_mask);
        assert(arr.active_mask == (((1ULL << M) - 1) & ~(1ULL << (M - 1))));
        assert(arr.template get<0>(1) == exp_1);
        assert(arr.template get<0>(2) == exp_2);
        assert(arr.template get<0>(3) == exp_end);

        // for_each (early exit) + update
        uint32_t visited = 0;
        arr.for_each([&](uint32_t, PriceT, const LevelData &) {
            ++visited;
            return visited < 2;
        });
        assert(visited == 2);

        arr.template update<0>(1, [](PriceT &p) { p = static_cast<PriceT>(p + 7); });
        assert(arr.template get<0>(1) == static_cast<PriceT>(exp_1 + 7));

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
        src.template scatter_to<1>(bucket, 1, 2, _mm512_load_si512(slots));

        assert(bucket.count() == 2);
        assert(bucket.template get<0>(5).id == 4 && bucket.template get<0>(5).orders.size() == 2);
        assert(bucket.template get<0>(19).id == 2 && bucket.template get<0>(19).orders.size() == 3);

        // Moved-from slots in src should have empty vectors
        assert(src.template get<1>(1).orders.empty());
        assert(src.template get<1>(2).orders.empty());

        // Gather from sparse bucket slots into dst at offset 1
        dst.insert(0, 999ULL, TrackedOrderList{9, {99}});
        bucket.template gather_to<1, 0>(dst, 1, slot_bits, Overloaded
        {
            [](__m512i vslots_u8, uint64_t) -> __m512i
            {
                using PTr = RegTraits<uint64_t>;
                return PTr::add(PTr::set(2000ULL), PTr::cvtepu8(vslots_u8));
            },
            [](uint32_t slot) -> uint64_t
            {
                return 2000ULL + slot;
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

    // 4. Full-array multi-chunk gather_to (12 items > BATCH = 8) + mixed copied/generated columns
    {
        TestArrayHolder<USE_PTR, 64, uint64_t, QuoteData64> src_h;
        TestArrayHolder<USE_PTR, 64, uint64_t, QuoteData64> dst_h;
        auto &src = src_h.get();
        auto &dst = dst_h.get();

        constexpr uint32_t sparse12[] = {0, 2, 5, 9, 14, 19, 25, 31, 38, 45, 54, 63};
        for (uint32_t i = 0; i < 12; ++i)
            src.set(sparse12[i], 200ULL + i, QuoteData64::make(i));

        // 4a. Multi-chunk 1-to-1 gather_to (12 items across 2 chunks: 8 + 4)
        uint64_t moved12 = src.gather_to(dst, 3, src.active_mask);
        assert(moved12 == (_bzhi_u64(UINT64_MAX, 12) << 3));
        assert(dst.active_mask == moved12);
        for (uint32_t i = 0; i < 12; ++i)
        {
            assert(dst.template get<0>(3 + i) == 200ULL + i);
            assert(dst.template get<1>(3 + i) == QuoteData64::make(i));
        }

        // 4b. Multi-chunk self-compaction (12 sparse items -> slots 0..11)
        uint64_t self12 = src.gather_to(src, 0, src.active_mask);
        assert(self12 == (_bzhi_u64(UINT64_MAX, 11) << 1)); // slot 0 stayed, slots 1..11 moved
        assert(src.active_mask == _bzhi_u64(UINT64_MAX, 12));
        for (uint32_t i = 0; i < 12; ++i)
        {
            assert(src.template get<0>(i) == 200ULL + i);
            assert(src.template get<1>(i) == QuoteData64::make(i));
        }

        // 4c. Mixed generated Col 0 + copied Col 1 (gather_to<2, 1> across 12 items)
        dst.clear();
        uint64_t gen12 = src.template gather_to<2, 1>(dst, 2, src.active_mask, Overloaded
        {
            [](__m512i vslots_u8, uint64_t) -> __m512i
            {
                return _mm512_add_epi64(_mm512_set1_epi64(9000ULL), _mm512_cvtepu8_epi64(_mm512_castsi512_si128(vslots_u8)));
            },
            [](uint32_t slot) -> uint64_t
            {
                return 9000ULL + slot;
            }
        });
        assert(gen12 == (_bzhi_u64(UINT64_MAX, 12) << 2));
        for (uint32_t i = 0; i < 12; ++i)
        {
            assert(dst.template get<0>(2 + i) == 9000ULL + i);
            assert(dst.template get<1>(2 + i) == QuoteData64::make(i));
        }
    }

    // 5. All NUM_REGS dispatch paths (1, 2, 3, 4, 5, 8) across element sizes (1B, 2B, 4B, 8B)
    {
        auto verify_num_regs = []<typename ElemT, uint32_t CAP>()
        {
            TestArrayHolder<USE_PTR, CAP, ElemT> src_h;
            TestArrayHolder<USE_PTR, CAP, ElemT> dst_h;
            auto &src = src_h.get();
            auto &dst = dst_h.get();

            for (uint32_t i = 0; i < CAP; ++i)
                src.set(i, static_cast<ElemT>(i + 10));

            constexpr uint32_t LANES    = 64u / sizeof(ElemT);
            constexpr uint32_t NUM_REGS = (CAP + LANES - 1) / LANES;
            uint64_t mask = 0;
            for (uint32_t r = 0; r < NUM_REGS; ++r)
            {
                uint32_t first = r * LANES;
                uint32_t last  = std::min<uint32_t>(CAP - 1, (r + 1) * LANES - 1);
                mask |= (1ULL << first) | (1ULL << last);
            }

            uint32_t expected_cnt = static_cast<uint32_t>(std::popcount(mask));
            uint64_t moved        = src.gather_to(dst, 1, mask);
            assert(moved == (_bzhi_u64(UINT64_MAX, expected_cnt) << 1));
            assert(dst.active_mask == moved);

            uint32_t out_i = 0;
            for (uint32_t s : BitRange{mask})
            {
                assert(dst.template get<0>(1 + out_i) == static_cast<ElemT>(s + 10));
                ++out_i;
            }
        };

        verify_num_regs.template operator()<uint8_t,  64>(); // NUM_REGS == 1
        verify_num_regs.template operator()<uint16_t, 32>(); // NUM_REGS == 1
        verify_num_regs.template operator()<uint32_t, 16>(); // NUM_REGS == 1
        verify_num_regs.template operator()<uint64_t, 8>();  // NUM_REGS == 1
        verify_num_regs.template operator()<uint16_t, 64>(); // NUM_REGS == 2
        verify_num_regs.template operator()<uint32_t, 32>(); // NUM_REGS == 2
        verify_num_regs.template operator()<uint64_t, 16>(); // NUM_REGS == 2
        verify_num_regs.template operator()<uint32_t, 48>(); // NUM_REGS == 3
        verify_num_regs.template operator()<uint64_t, 24>(); // NUM_REGS == 3
        verify_num_regs.template operator()<uint32_t, 64>(); // NUM_REGS == 4
        verify_num_regs.template operator()<uint64_t, 32>(); // NUM_REGS == 4
        verify_num_regs.template operator()<uint64_t, 40>(); // NUM_REGS == 5
        verify_num_regs.template operator()<uint64_t, 64>(); // NUM_REGS == 8        
    }

    std::println("[PASS] test_masked_array_gather_and_self_compact (USE_PTR={})", USE_PTR);
}

template <bool USE_PTR = false>
void test_masked_array_scatter()
{
    assert(TrackedOrderList::live_objects == 0);

    // 1. Multi-chunk 1-to-1 scatter_to (COUNT = 12 > BATCH = 8 for uint64_t) with SIMD + TrackedOrderList
    {
        TestArrayHolder<USE_PTR, 16, uint64_t, TrackedOrderList> src_h;
        TestArrayHolder<USE_PTR, 64, uint64_t, TrackedOrderList> dst_h;
        auto &src = src_h.get();
        auto &dst = dst_h.get();

        constexpr uint32_t SRC_OFFSET = 2;
        constexpr uint32_t COUNT      = 12;
        for (uint32_t i = 0; i < SRC_OFFSET + COUNT; ++i)
            src.append(1000ULL + i, TrackedOrderList::make(i));

        alignas(64) uint32_t target_slots[16]{0, 3, 7, 8, 15, 16, 23, 31, 32, 40, 55, 63};
        uint64_t slot_bits = 0;
        for (uint32_t i = 0; i < COUNT; ++i)
            slot_bits |= (1ULL << target_slots[i]);

        src.scatter_to(dst, SRC_OFFSET, COUNT, _mm512_load_si512(target_slots));

        assert(dst.active_mask == slot_bits);
        assert(dst.count() == COUNT);
        for (uint32_t i = 0; i < COUNT; ++i)
        {
            uint32_t slot = target_slots[i];
            assert(dst.template get<0>(slot) == 1000ULL + SRC_OFFSET + i);
            assert(dst.template get<1>(slot) == TrackedOrderList::make(SRC_OFFSET + i));
            assert(src.template get<1>(SRC_OFFSET + i).orders.empty());
        }

        dst.clear();
        src.clear();
    }
    assert(TrackedOrderList::live_objects == 0);

    // 2. Mixed copied + generated columns (scatter_to<0, 2>) across SIMD and non-SIMD LevelData types
    auto run_scatter_gen = []<typename LevelData>()
    {
        TestArrayHolder<USE_PTR, 16, uint64_t, LevelData> src_h;
        TestArrayHolder<USE_PTR, 64, uint64_t, LevelData> dst_h;
        auto &src = src_h.get();
        auto &dst = dst_h.get();

        constexpr uint32_t SRC_OFFSET = 1;
        constexpr uint32_t COUNT      = 4;
        for (uint32_t i = 0; i < SRC_OFFSET + COUNT; ++i)
            src.append(500ULL + i * 10, LevelData::make(i));

        alignas(64) uint32_t target_slots[16]{4, 18, 45, 61};
        uint64_t slot_bits = 0;
        for (uint32_t i = 0; i < COUNT; ++i)
            slot_bits |= (1ULL << target_slots[i]);

        src.template scatter_to<0, 2>(dst, SRC_OFFSET, COUNT, _mm512_load_si512(target_slots), Overloaded
        {
            [&](uint32_t off, uint32_t) -> __m512i
            {
                if constexpr (std::same_as<LevelData, QuoteData64>)
                {
                    const auto *ptr = reinterpret_cast<const std::byte *>(src.template column<0>().regs) + off * sizeof(uint64_t);
                    __m512i vp      = _mm512_loadu_si512(ptr);
                    __m512i vqty    = _mm512_and_si512(vp, _mm512_set1_epi64(0xFFFFFFFFULL));
                    __m512i vcnt    = _mm512_slli_epi64(_mm512_set1_epi64(42ULL), 32);
                    return _mm512_or_si512(vqty, vcnt);
                }
                return _mm512_setzero_si512();

            },
            [&](uint32_t src_idx) -> LevelData
            {
                if constexpr (std::same_as<LevelData, QuoteData64>)
                    return QuoteData64{static_cast<uint32_t>(src.template get<0>(src_idx)), 42u};
                else
                    return LevelData::make(static_cast<uint32_t>(src.template get<0>(src_idx)));
            }
        });

        assert(dst.active_mask == slot_bits);
        for (uint32_t i = 0; i < COUNT; ++i)
        {
            uint32_t slot   = target_slots[i];
            uint64_t exp_px = 500ULL + (SRC_OFFSET + i) * 10;
            assert(dst.template get<0>(slot) == exp_px);
            if constexpr (std::same_as<LevelData, QuoteData64>)
                assert(dst.template get<1>(slot) == (QuoteData64{static_cast<uint32_t>(exp_px), 42u}));
            else
                assert(dst.template get<1>(slot) == LevelData::make(static_cast<uint32_t>(exp_px)));
        }

        dst.clear();
        src.clear();
    };

    run_scatter_gen.template operator()<QuoteData64>();
    run_scatter_gen.template operator()<LargeQuote24>();
    run_scatter_gen.template operator()<TrackedOrderList>();
    assert(TrackedOrderList::live_objects == 0);

    std::println("[PASS] test_masked_array_scatter (USE_PTR={})", USE_PTR);
}
}

void test_masked_array()
{
    using namespace test_ma;
    auto check_no_leaks = []() { assert(TrackedOrderList::live_objects == 0); };

    template for (constexpr bool USE_PTR : {false, true})
    {
        test_masked_array_suite<24, uint64_t, QuoteData64, std::less<>, USE_PTR>("MaskedArray<24, uint64_t, QuoteData64, std::less<>>");
        test_masked_array_suite<24, uint64_t, QuoteData64, std::greater<>, USE_PTR>("MaskedArray<24, uint64_t, QuoteData64, std::greater<>>");
        test_masked_array_suite<32, uint32_t, QuoteData32, std::less<>, USE_PTR>("MaskedArray<32, uint32_t, QuoteData32, std::less<>>");
        test_masked_array_suite<32, uint32_t, QuoteData32, std::greater<>, USE_PTR>("MaskedArray<32, uint32_t, QuoteData32, std::greater<>>");
        test_masked_array_suite<64, uint64_t, QuoteData64, std::less<>, USE_PTR>("MaskedArray<64, uint64_t, QuoteData64, std::less<>>");
        test_masked_array_suite<64, uint64_t, QuoteData64, std::greater<>, USE_PTR>("MaskedArray<64, uint64_t, QuoteData64, std::greater<>>");

        test_masked_array_suite<8, uint64_t, QuoteData64, std::less<>, USE_PTR>("MaskedArray<8, uint64_t, QuoteData64, std::less<>>");
        
        test_masked_array_suite<32, uint64_t, QuoteData64, std::less<>, USE_PTR>("MaskedArray<32, uint64_t, QuoteData64, std::less<>>");
        test_masked_array_suite<64, uint16_t, QuoteData32, std::less<>, USE_PTR>("MaskedArray<64, uint16_t, QuoteData32, std::less<>>");
        test_masked_array_suite<64, uint8_t, QuoteData32, std::less<>, USE_PTR>("MaskedArray<64, uint8_t, QuoteData32, std::less<>>");
        test_masked_array_suite<5,  uint64_t, QuoteData64, std::less<>, USE_PTR>("MaskedArray<5, uint64_t, QuoteData64, std::less<>>");
        test_masked_array_suite<12, uint64_t, QuoteData64, std::less<>, USE_PTR>("MaskedArray<12, uint64_t, QuoteData64, std::less<>>");
        test_masked_array_suite<20, uint32_t, QuoteData32, std::less<>, USE_PTR>("MaskedArray<20, uint32_t, QuoteData32, std::less<>>");
        test_masked_array_suite<24, uint64_t, LargeQuote24, std::less<>, USE_PTR>("MaskedArray<24, uint64_t, LargeQuote24, std::less<>>");
        test_masked_array_suite<24, uint64_t, LargeQuote24, std::greater<>, USE_PTR>("MaskedArray<24, uint64_t, LargeQuote24, std::greater<>>");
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

