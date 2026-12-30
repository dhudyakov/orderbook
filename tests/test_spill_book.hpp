#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <map>
#include <print>
#include <random>

#include "../spill_book.hpp"

namespace test_sb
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


template <typename PriceT, PriceT TICK_SIZE = 1, typename LevelData, typename Compare>
void test_spill_book_suite(const char *label)
{
    using Pool = BucketPool<256, PriceT, LevelData>;
    using Book = SpillBook<Pool, TICK_SIZE, Compare>;
    constexpr uint32_t LANES = Book::BATCH_LANES;

    Pool pool;
    Book book(pool);
    assert(book.empty());

    std::map<PriceT, std::map<PriceT, LevelData, Compare>, Compare> ref;
    std::mt19937_64 rng(42);

    auto make_data = [](uint32_t seed) -> LevelData
    {
        if constexpr (sizeof(LevelData) == 1)
            return static_cast<LevelData>(1 + (seed % 250));
        else if constexpr (sizeof(LevelData) == 2)
            return static_cast<LevelData>(1 + (seed % 60000));
        else if constexpr (sizeof(LevelData) == 4)
            return QuoteData32{seed};
        else
            return QuoteData64{seed, 1 + (seed % 7)};
    };

    auto ref_insert = [&](PriceT p, const LevelData &d)
    {
        ref[static_cast<PriceT>((p / TICK_SIZE) >> 6)][p] = d;
    };

    auto expected_best_price = [&]() -> PriceT
    {
        return ref.begin()->second.begin()->first;
    };

    // 1. Sparse add_level + in-place updates across multiple 64-tick buckets
    for (uint32_t i = 0; i < 600; ++i)
    {
        PriceT p = static_cast<PriceT>((64 + (rng() % 4096)) * TICK_SIZE);
        uint32_t seed = 10 + i;
        LevelData d = make_data(seed);
        if constexpr (std::is_same_v<LevelData, QuoteData64>)
            book.add_level(p, uint64_t{seed}, uint64_t{1 + (seed % 7)});
        else
            book.add_level(p, d);
        ref_insert(p, d);

        assert(!book.empty());
        assert(book.best_price() == expected_best_price());
    }

    // 2. No-op update_level / remove_level on missing slots + in-place update_level
    {
        book.remove_level(static_cast<PriceT>(63 * TICK_SIZE));
        book.update_level(static_cast<PriceT>(63 * TICK_SIZE), [&](LevelData &) noexcept
        {
            assert(false && "update_level must not invoke callback on missing bucket");
        });

        auto &first_bucket = ref.begin()->second;
        PriceT active_p = first_bucket.begin()->first;
        LevelData updated = make_data(77777);
        book.update_level(active_p, [&](LevelData &cur) noexcept
        {
            cur = updated;
        });
        first_bucket[active_p] = updated;
        assert(book.best_price() == expected_best_price());
    }

    // 2b. insert_or_update_level (inserts missing levels + mutates existing levels in-place)
    {
        PriceT exist_bid = ref.begin()->first;
        for (uint32_t off = 0; off < 64; ++off)
        {
            PriceT candidate = static_cast<PriceT>(((exist_bid << 6) + off) * TICK_SIZE);
            if (!ref[exist_bid].contains(candidate))
            {
                LevelData d_init = make_data(11111);
                book.insert_or_update_level(candidate, [&](LevelData &cur) noexcept
                {
                    assert(cur == LevelData{});
                    cur = d_init;
                });
                ref_insert(candidate, d_init);
                assert(book.best_price() == expected_best_price());

                LevelData d_next = make_data(22222);
                book.insert_or_update_level(candidate, [&](LevelData &cur) noexcept
                {
                    assert(cur == d_init);
                    cur = d_next;
                });
                ref_insert(candidate, d_next);
                assert(book.best_price() == expected_best_price());
                break;
            }
        }

        PriceT new_p = static_cast<PriceT>((128 + 7) * TICK_SIZE);
        LevelData d_new = make_data(33333);
        book.insert_or_update_level(new_p, [&](LevelData &cur) noexcept { cur = d_new; });
        ref_insert(new_p, d_new);
        assert(book.best_price() == expected_best_price());
    }

    // 3. Full-batch push_front (COUNT == BATCH_LANES) + second push_front merging into same bucket
    {
        MaskedArray<32, PriceT, LevelData> src;

        PriceT front_bid_ticks = (Compare{}(0ULL, 1ULL)
                                      ? static_cast<PriceT>(1)
                                      : static_cast<PriceT>(ref.begin()->first + 2)) << 6;
        PriceT front_base = static_cast<PriceT>(front_bid_ticks * TICK_SIZE);

        constexpr uint32_t SRC_OFFSET = 3;
        constexpr uint32_t COUNT = LANES;

        for (uint32_t k = 0; k < COUNT; ++k)
        {
            uint32_t slot = (k == COUNT - 1) ? 63u : (k * 4u);
            PriceT p = Compare{}(0ULL, 1ULL)
                           ? static_cast<PriceT>(front_base + slot * TICK_SIZE)
                           : static_cast<PriceT>(front_base + (63u - slot) * TICK_SIZE);
            LevelData d = make_data(9000 + k);
            src.set(SRC_OFFSET + k, p, d);
            ref_insert(p, d);
        }

        book.push_front(front_base, src, SRC_OFFSET, COUNT);
        assert(book.best_price() == expected_best_price());

        MaskedArray<32, PriceT, LevelData> src2;
        for (uint32_t k = 0; k < 3; ++k)
        {
            uint32_t slot = 2u + k * 4u;
            PriceT p = Compare{}(0ULL, 1ULL)
                           ? static_cast<PriceT>(front_base + slot * TICK_SIZE)
                           : static_cast<PriceT>(front_base + (63u - slot) * TICK_SIZE);
            LevelData d = make_data(9500 + k);
            src2.set(2 + k, p, d);
            ref_insert(p, d);
        }

        book.push_front(front_base, src2, 2, 3);
        assert(book.best_price() == expected_best_price());
    }

    // 4. Partial pop (needed = 3 < LANES) followed by full-batch drains (needed = LANES)
    uint32_t step = 0;
    while (!ref.empty())
    {
        assert(!book.empty());

        MaskedArray<32, PriceT, LevelData> dst;
        constexpr uint32_t DST_OFFSET = 3;
        uint32_t req = (step++ % 3 == 0) ? 3U : LANES;

        uint32_t cnt = book.pop_front(dst, DST_OFFSET, req);
        assert(cnt > 0 && cnt <= req);
        assert(dst.active_mask == (_bzhi_u64(UINT64_MAX, cnt) << DST_OFFSET));

        for (uint32_t i = 0; i < cnt; ++i)
        {
            auto bucket_it = ref.begin();
            auto slot_it = bucket_it->second.begin();

            assert(dst.template get<0>(DST_OFFSET + i) == slot_it->first);
            assert(dst.template get<1>(DST_OFFSET + i) == slot_it->second);

            bucket_it->second.erase(slot_it);
            if (bucket_it->second.empty())
                ref.erase(bucket_it);
        }
    }

    assert(book.empty());
    assert(pool.empty());

    // 5. clear() releases all buckets back to pool and allows clean reuse
    for (uint32_t b = 1; b <= 16; ++b)
        book.add_level(static_cast<PriceT>((b << 6) * TICK_SIZE), make_data(4000 + b));
    assert(!book.empty() && pool.size() == 16);
    book.clear();
    assert(book.empty() && pool.empty());

    book.add_level(static_cast<PriceT>(64 * TICK_SIZE), make_data(5555));
    assert(!book.empty() && book.best_price() == static_cast<PriceT>(64 * TICK_SIZE));
    book.clear();
    assert(book.empty() && pool.empty());
    
    // 6. sweep(): strict price-priority consumption across multiple buckets, partial level fill, and full drain
    {
        // 6a. Empty book is a clean no-op
        book.sweep(static_cast<PriceT>(1000 * TICK_SIZE), [](PriceT, LevelData &) -> std::pair<bool, bool>
        {
            assert(false && "sweep must not invoke callback on empty book");
            return {false, false};
        });

        // Populate 4 buckets with 4 levels each (16 levels total)
        std::map<PriceT, LevelData, Compare> flat_ref;
        for (uint32_t b = 10; b < 14; ++b)
        {
            PriceT base = static_cast<PriceT>((b << 6) * TICK_SIZE);
            for (uint32_t s = 0; s < 4; ++s)
            {
                PriceT p = static_cast<PriceT>(base + (s * 10 + 3) * TICK_SIZE);
                LevelData d = make_data(8000 + b * 10 + s);
                book.add_level(p, d);
                flat_ref[p] = d;
            }
        }

        // 6b. Sweep 6 levels (drains 1st bucket completely, partially consumes 2nd bucket, mutates 7th level in-place)
        uint32_t visited = 0;
        PriceT stop_limit = Compare{}(0ULL, 1ULL)
                                ? std::numeric_limits<PriceT>::max()
                                : PriceT{0};

        book.sweep(stop_limit, [&](PriceT p, LevelData &cur) -> std::pair<bool, bool>
        {
            auto it = flat_ref.begin();
            assert(it != flat_ref.end());
            assert(p == it->first);
            assert(cur == it->second);

            ++visited;
            if (visited <= 6)
            {
                flat_ref.erase(it);
                return {true, true}; // erase level and continue
            }

            // 7th level: partially consume (mutate in-place, keep level, stop sweeping)
            LevelData modified = make_data(99999);
            cur = modified;
            it->second = modified;
            return {false, false};
        });

        assert(visited == 7);
        assert(!book.empty());
        assert(book.best_price() == flat_ref.begin()->first);

        // 6c. Sweep with tight limit_price that stops before best_price (no-op)
        PriceT tight_limit = Compare{}(0ULL, 1ULL)
                                 ? static_cast<PriceT>(book.best_price() - TICK_SIZE)
                                 : static_cast<PriceT>(book.best_price() + TICK_SIZE);
        book.sweep(tight_limit, [](PriceT, LevelData &) -> std::pair<bool, bool>
        {
            assert(false && "sweep must stop immediately when comp(limit_price, price)");
            return {false, false};
        });
        assert(book.best_price() == flat_ref.begin()->first);

        // 6d. Sweep all remaining levels up to the worst price in flat_ref
        PriceT worst_remaining = flat_ref.rbegin()->first;
        book.sweep(worst_remaining, [&](PriceT p, LevelData &cur) -> std::pair<bool, bool>
        {
            auto it = flat_ref.begin();
            assert(it != flat_ref.end());
            assert(p == it->first);
            assert(cur == it->second);
            flat_ref.erase(it);
            return {true, true};
        });

        assert(flat_ref.empty());
        assert(book.empty());
        assert(pool.empty());
    }

    std::println("[PASS] {}", label);
}

template <typename PriceT, typename LevelData>
void test_shared_pool_both_sides(const char *label)
{
    using Pool = BucketPool<256, PriceT, LevelData>;
    using AskBook = SpillBook<Pool, 1, std::less<>>;
    using BidBook = SpillBook<Pool, 1, std::greater<>>;

    Pool pool;
    AskBook asks(pool);
    BidBook bids(pool);

    auto make_data = [](uint32_t seed) -> LevelData
    {
        if constexpr (sizeof(LevelData) == 4)
            return QuoteData32{seed};
        else
            return QuoteData64{seed, 1 + (seed % 5)};
    };

    for (uint32_t b = 1; b <= 64; ++b)
    {
        asks.add_level(static_cast<PriceT>((b + 100) << 6), make_data(b));
        bids.add_level(static_cast<PriceT>(b << 6), make_data(1000 + b));
    }

    assert(asks.best_price() == static_cast<PriceT>(101ULL << 6));
    assert(bids.best_price() == static_cast<PriceT>(64ULL << 6));

    MaskedArray<32, PriceT, LevelData> dst;
    while (!asks.empty())
    {
        dst.clear();
        asks.pop_front(dst, 0, AskBook::BATCH_LANES);
    }

    for (uint32_t b = 65; b <= 128; ++b)
        bids.add_level(static_cast<PriceT>(b << 6), make_data(2000 + b));
    assert(bids.best_price() == static_cast<PriceT>(128ULL << 6));

    uint32_t drained = 0;
    while (!bids.empty())
    {
        dst.clear();
        drained += bids.pop_front(dst, 0, BidBook::BATCH_LANES);
    }
    assert(drained == 128);
    assert(pool.empty());
    std::println("[PASS] {}", label);
}

template <typename PriceT, PriceT TICK_SIZE, typename LevelData, typename Compare>
void test_spill_book_bad_inputs_case(const char *label)
{
    constexpr size_t SMALL_SLAB = min_slab_size<int, Bucket<PriceT, LevelData>>(16);
    using Pool = Slab<int, Bucket<PriceT, LevelData>, SMALL_SLAB>;
    using Book = SpillBook<Pool, TICK_SIZE, Compare>;

    Pool pool;
    Book book(pool);

    auto make_data = [](uint32_t seed) -> LevelData
    {
        if constexpr (sizeof(LevelData) == 4)
            return QuoteData32{seed};
        else
            return QuoteData64{seed, 1 + (seed % 5)};
    };

    // 1. Unaligned prices (price % TICK_SIZE != 0) across add / insert_or_update / update / remove / push_front
    if constexpr (TICK_SIZE > 1)
    {
        for (uint32_t slot = 0; slot < 64; ++slot)
        {
            PriceT unaligned = static_cast<PriceT>((64 + slot) * TICK_SIZE + (TICK_SIZE - 1));
            book.add_level(unaligned, make_data(100 + slot));
            book.insert_or_update_level(unaligned, [&](LevelData &cur) noexcept { cur = make_data(200 + slot); });
            book.update_level(unaligned, [&](LevelData &cur) noexcept { cur = make_data(300 + slot); });
        }
        assert(!book.empty());

        MaskedArray<32, PriceT, LevelData> bad_src{};
        PriceT bucket_start = static_cast<PriceT>(128 * TICK_SIZE);
        for (uint32_t k = 0; k < Book::BATCH_LANES; ++k)
        {
            uint32_t slot = (k == Book::BATCH_LANES - 1) ? 63u : k * 3u;
            PriceT p = static_cast<PriceT>(bucket_start + slot * TICK_SIZE + (TICK_SIZE - 1));
            bad_src.set(k, p, make_data(400 + k));
        }
        book.push_front(bucket_start, bad_src, 0, Book::BATCH_LANES);

        for (uint32_t slot = 0; slot < 64; ++slot)
        {
            PriceT unaligned = static_cast<PriceT>((64 + slot) * TICK_SIZE + (TICK_SIZE - 1));
            book.remove_level(unaligned);
        }
    }

    // 2. Out-of-bucket prices inside push_front (slot 64 boundary, vdiff > MAX_DIFF, and wrapped negative vdiff)
    {
        MaskedArray<32, PriceT, LevelData> oob_src{};
        PriceT anchor = static_cast<PriceT>(256 * TICK_SIZE);
        oob_src.set(0, anchor, make_data(500));
        oob_src.set(1, static_cast<PriceT>(anchor + 64 * TICK_SIZE), make_data(501)); // exact slot-64 off-by-one
        oob_src.set(2, static_cast<PriceT>(64 * TICK_SIZE), make_data(502));
        book.push_front(anchor, oob_src, 0, 2);
        book.push_front(anchor, oob_src, 0, 3);
    }

    // 3. Extreme prices near std::numeric_limits<PriceT>::max() and bucket_id > MAX_BUCKET_ID (64-bit)
    {
        constexpr PriceT MAX_P = std::numeric_limits<PriceT>::max();
        for (PriceT offset = 0; offset < 128; ++offset)
        {
            PriceT extreme = static_cast<PriceT>(MAX_P - offset);
            book.add_level(extreme, make_data(600 + static_cast<uint32_t>(offset)));
            book.insert_or_update_level(extreme, [&](LevelData &cur) noexcept { cur = make_data(700); });
            book.update_level(extreme, [&](LevelData &cur) noexcept { cur = make_data(800); });
            book.remove_level(extreme);
        }

        if constexpr (sizeof(PriceT) == 8)
        {
            constexpr PriceT OVERFLOW_BUCKET_PRICE = static_cast<PriceT>((1ULL << 44) * (uint64_t(TICK_SIZE) << 6));
            if constexpr (OVERFLOW_BUCKET_PRICE > 0)
            {
                book.add_level(OVERFLOW_BUCKET_PRICE, make_data(901));
                book.insert_or_update_level(OVERFLOW_BUCKET_PRICE, [&](LevelData &cur) noexcept { cur = make_data(902); });
                book.update_level(OVERFLOW_BUCKET_PRICE, [&](LevelData &cur) noexcept { cur = make_data(903); });
                book.remove_level(OVERFLOW_BUCKET_PRICE);

                MaskedArray<32, PriceT, LevelData> hi_src{};
                hi_src.set(0, OVERFLOW_BUCKET_PRICE, make_data(904));
                book.push_front(OVERFLOW_BUCKET_PRICE, hi_src, 0, 1);
            }
        }
    }

    // 4. Pool exhaustion: insert more distinct buckets than Pool::max_size()
    {
        const uint32_t cap = static_cast<uint32_t>(Pool::max_size());
        for (uint32_t b = 1; b <= cap + 64; ++b)
        {
            PriceT p = static_cast<PriceT>((b << 6) * TICK_SIZE);
            book.add_level(p, make_data(1000 + b));
            book.insert_or_update_level(p, [&](LevelData &cur) noexcept { cur = make_data(2000 + b); });
        }
        assert(pool.full());
        assert(pool.size() == cap);

        PriceT existing_p = static_cast<PriceT>((1ULL << 6) * TICK_SIZE);
        book.update_level(existing_p, [&](LevelData &cur) noexcept { cur = make_data(9999); });

        MaskedArray<32, PriceT, LevelData> full_src{};
        PriceT extra_base = static_cast<PriceT>(((cap + 100) << 6) * TICK_SIZE);
        full_src.set(0, extra_base, make_data(8888));
        book.push_front(extra_base, full_src, 0, 1);
        assert(pool.size() == cap);
    }

    // 5. Drain everything and verify book returns to empty without leaks or crashes
    MaskedArray<32, PriceT, LevelData> dst;
    while (!book.empty())
    {
        dst.clear();
        uint32_t popped = book.pop_front(dst, 0, Book::BATCH_LANES);
        assert(popped > 0 && popped <= Book::BATCH_LANES);
    }
    assert(book.empty());
    assert(pool.empty());

    std::println("[PASS] {}", label);
}
}

void test_spill_book()
{
    using namespace test_sb;

    // Sub-dollar / raw 1-tick ($0.0001)
    test_spill_book_suite<uint64_t, 1, QuoteData64, std::less<>>("SpillBook u64 tick=1 min");
    test_spill_book_suite<uint64_t, 1, QuoteData64, std::greater<>>("SpillBook u64 tick=1 max");
    test_spill_book_suite<uint32_t, 1, QuoteData32, std::less<>>("SpillBook u32 tick=1 min");
    test_spill_book_suite<uint32_t, 1, QuoteData32, std::greater<>>("SpillBook u32 tick=1 max");

    // Standard US Equities penny tick ($0.01 = 100 at 10,000 scale)
    test_spill_book_suite<uint64_t, 100, QuoteData64, std::less<>>("SpillBook u64 tick=100 ($0.01) min");
    test_spill_book_suite<uint32_t, 100, QuoteData32, std::less<>>("SpillBook u32 tick=100 ($0.01) min");
    test_spill_book_suite<uint32_t, 100, QuoteData32, std::greater<>>("SpillBook u32 tick=100 ($0.01) max");

    // Half-penny Reg NMS tick-constrained equities ($0.005 = 50 at 10,000 scale)
    test_spill_book_suite<uint64_t, 50, QuoteData64, std::less<>>("SpillBook u64 tick=50 ($0.005) min");
    test_spill_book_suite<uint64_t, 50, QuoteData64, std::greater<>>("SpillBook u64 tick=50 ($0.005) max");

    // CME E-mini ES/NQ quarter-point tick (0.25 = 25 at 100 scale)
    test_spill_book_suite<uint64_t, 25, QuoteData64, std::less<>>("SpillBook u64 tick=25 (0.25) min");
    test_spill_book_suite<uint64_t, 25, QuoteData64, std::greater<>>("SpillBook u64 tick=25 (0.25) max");

    test_shared_pool_both_sides<uint64_t, QuoteData64>("SharedPool<uint64_t, QuoteData64>");
    test_shared_pool_both_sides<uint32_t, QuoteData32>("SharedPool<uint32_t, QuoteData32>");
    test_shared_pool_both_sides<uint32_t, QuoteData64>("SharedPool<uint32_t, QuoteData64>");
    test_shared_pool_both_sides<uint64_t, QuoteData32>("SharedPool<uint64_t, QuoteData32>");

    test_spill_book_bad_inputs_case<uint64_t, 1, QuoteData64, std::less<>>("SpillBook bad-input u64 tick=1 min");
    test_spill_book_bad_inputs_case<uint64_t, 1, QuoteData64, std::greater<>>("SpillBook bad-input u64 tick=1 max");
    test_spill_book_bad_inputs_case<uint64_t, 25, QuoteData64, std::less<>>("SpillBook bad-input u64 tick=25 min");
    test_spill_book_bad_inputs_case<uint64_t, 25, QuoteData64, std::greater<>>("SpillBook bad-input u64 tick=25 max");
    test_spill_book_bad_inputs_case<uint64_t, 31'250'000ULL, QuoteData64, std::less<>>("SpillBook bad-input u64 tick=31.25M min");
    test_spill_book_bad_inputs_case<uint64_t, 31'250'000ULL, QuoteData64, std::greater<>>("SpillBook bad-input u64 tick=31.25M max");
    test_spill_book_bad_inputs_case<uint32_t, 100, QuoteData32, std::less<>>("SpillBook bad-input u32 tick=100 min");
    test_spill_book_bad_inputs_case<uint32_t, 100, QuoteData32, std::greater<>>("SpillBook bad-input u32 tick=100 max");
}
