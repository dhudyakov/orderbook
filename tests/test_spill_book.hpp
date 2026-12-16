#pragma once

#include <cassert>
#include <map>
#include <random>
#include <print>

#include "../spill_book.hpp"


template <typename PriceT, typename LevelData, typename Compare>
void test_spill_book_suite(const char *label)
{
    using Book = SpillBook<PriceT, LevelData, 256, Compare>;
    constexpr uint32_t LANES = Book::BATCH_LANES;

    typename Book::Pool pool;
    Book book(pool);
    assert(book.empty());

    std::map<PriceT, std::map<PriceT, LevelData, Compare>, Compare> ref;
    std::mt19937_64 rng(42);

    auto make_data = [](uint32_t seed) -> LevelData
    {
        if constexpr (sizeof(LevelData) == 4)
            return QuoteData32{seed};
        else
            return QuoteData64{seed, 1 + (seed % 7)};
    };

    auto ref_insert = [&](PriceT p, const LevelData &d)
    {
        ref[static_cast<PriceT>(p >> 6)][p] = d;
    };

    auto expected_best_price = [&]() -> PriceT
    {
        return ref.begin()->second.begin()->first;
    };

    // 1. Sparse add_level + in-place updates across multiple 64-tick buckets
    for (uint32_t i = 0; i < 600; ++i)
    {
        PriceT p = static_cast<PriceT>(64 + (rng() % 4096));
        LevelData d = make_data(10 + i);
        book.add_level(p, d);
        ref_insert(p, d);

        assert(!book.empty());
        assert(book.best_price() == expected_best_price());
    }

    // 2. No-op update_level / remove_level on missing slots inside active buckets + in-place update_level
    {
        // Completely missing bucket
        book.remove_level(static_cast<PriceT>(63));
        book.update_level(static_cast<PriceT>(63), [&](LevelData &) noexcept -> bool
        {
            assert(false && "update_level must not invoke callback on missing bucket");
            return false; 
        });

        // Missing slot inside an existing active bucket (shared bucket_id)
        for (const auto &[bid, inner] : ref)
        {
            for (uint32_t off = 0; off < 64; ++off)
            {
                PriceT candidate = static_cast<PriceT>((bid << 6) + off);
                if (!inner.contains(candidate))
                {
                    book.update_level(candidate, [&](LevelData &) noexcept -> bool
                    {
                        assert(false && "update_level must not invoke callback on inactive slot in active bucket");
                        return false; 
                    });
                    book.remove_level(candidate);
                    assert(book.best_price() == expected_best_price());
                    break;
                }
            }
            break;
        }

        // In-place update_level on an existing active level
        auto &first_bucket = ref.begin()->second;
        PriceT active_p = first_bucket.begin()->first;
        LevelData updated = make_data(77777);
        book.update_level(active_p, [&](LevelData &cur) noexcept -> bool
        {
            cur = updated;
            return true; 
        });
        first_bucket[active_p] = updated;
        assert(book.best_price() == expected_best_price());
    }

    // 2b. insert_or_update_level (inserts missing levels + mutates existing levels in-place)
    {
        // Insert into an existing bucket
        PriceT exist_bid = ref.begin()->first;
        for (uint32_t off = 0; off < 64; ++off)
        {
            PriceT candidate = static_cast<PriceT>((exist_bid << 6) + off);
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

                // Mutate that same level in place via insert_or_update_level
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

        // Insert into a brand-new bucket via insert_or_update_level
        PriceT new_p = static_cast<PriceT>(128 + 7);
        LevelData d_new = make_data(33333);
        book.insert_or_update_level(new_p, [&](LevelData &cur) noexcept { cur = d_new; });
        ref_insert(new_p, d_new);
        assert(book.best_price() == expected_best_price());
    }

    // 3. Single-bucket push_front (new front bucket + second push_front merging into the same bucket)
    {
        MaskedArray<32, PriceT, LevelData> src;

        PriceT front_bid = (Compare{}(0ULL, 1ULL)
                               ? static_cast<PriceT>(1)
                               : static_cast<PriceT>(ref.begin()->first + 2)) <<6;

        constexpr uint32_t SRC_OFFSET = 5;
        constexpr uint32_t COUNT = 4;

        for (uint32_t k = 0; k < COUNT; ++k)
        {
            PriceT p = static_cast<PriceT>(front_bid + 8 + k * 4);
            LevelData d = make_data(9000 + k);
            src.set(SRC_OFFSET + k, p, d);
            ref_insert(p, d);
        }

        book.push_front(front_bid, src, SRC_OFFSET, COUNT);
        assert(book.best_price() == expected_best_price());

        MaskedArray<32, PriceT, LevelData> src2;
        for (uint32_t k = 0; k < 3; ++k)
        {
            PriceT p = static_cast<PriceT>(front_bid  + 12 + k * 4);
            LevelData d = make_data(9500 + k);
            src2.set(2 + k, p, d);
            ref_insert(p, d);
        }

        book.push_front(front_bid, src2, 2, 3);
        assert(book.best_price() == expected_best_price());
    }

    // 4. Partial pop_up_to (needed = 3 < LANES) followed by full-batch drains (needed = LANES)
    uint32_t step = 0;
    while (!ref.empty())
    {
        assert(!book.empty());

        MaskedArray<32, PriceT, LevelData> dst;
        constexpr uint32_t DST_OFFSET = 3;
        uint32_t req = (step++ % 3 == 0) ? 3U : LANES;

        uint32_t cnt = book.pop_up_to(dst, DST_OFFSET, req);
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
            {
                ref.erase(bucket_it);
            }
        }
    }

    assert(book.empty());
    std::println("[PASS] {}", label);
}

template <typename PriceT, typename LevelData>
void test_shared_pool_both_sides(const char *label)
{
    using Pool = BucketPool<PriceT, LevelData, 128>;
    using AskBook = SpillBook<PriceT, LevelData, 128, std::less<>>;
    using BidBook = SpillBook<PriceT, LevelData, 128, std::greater<>>;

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
        asks.pop_up_to(dst, 0, AskBook::BATCH_LANES);
    }

    for (uint32_t b = 65; b <= 128; ++b)
    {
        bids.add_level(static_cast<PriceT>(b << 6), make_data(2000 + b));
    }
    assert(bids.best_price() == static_cast<PriceT>(128ULL << 6));

    uint32_t drained = 0;
    while (!bids.empty())
    {
        dst.clear();
        drained += bids.pop_up_to(dst, 0, BidBook::BATCH_LANES);
    }
    assert(drained == 128);
    std::println("[PASS] {}", label);
}

struct TrackedPoolMeta
{
    static inline uint32_t live_instances = 0;

    uint64_t order_id;

    explicit TrackedPoolMeta(uint64_t id) : order_id(id)
    {
        ++live_instances;
    }

    ~TrackedPoolMeta()
    {
        --live_instances;
    }
};

void test_order_pool_suite()
{
    // 1. Sequential allocation & 64-slot block rollover
    {
        BlockPool<256, 64, uint32_t, uint64_t> pool;
        uint32_t prev = pool.INVALID_IDX;

        for (uint32_t i = 0; i < 150; ++i)
        {
            uint32_t idx = pool.allocate(prev, 100 + i, 1000ULL + i);
            assert(idx == i);
            assert(pool.is_live(idx));
            prev = idx;
        }

        const auto& cpool = pool;
        for (uint32_t i = 0; i < 150; ++i)
        {
            assert(cpool.get<0>(i) == 100 + i);
            assert(cpool.get<1>(i) == 1000ULL + i);
        }
    }

    // 2. Two interleaved levels stay isolated in separate blocks & recycle freed blocks
    {
        BlockPool<128, 64, uint32_t, uint64_t> pool;
        uint32_t prev_a = pool.INVALID_IDX;
        uint32_t prev_b = pool.INVALID_IDX;

        for (uint32_t i = 0; i < 64; ++i)
        {
            prev_a = pool.allocate(prev_a, 10 + i, 2000ULL + i);
            prev_b = pool.allocate(prev_b, 20 + i, 3000ULL + i);
            assert(prev_a == i);
            assert(prev_b == 64 + i);
        }

        // Deallocate block 0 (0..63) in reverse order
        for (uint32_t i = 64; i > 0; --i)
        {
            uint32_t idx = i - 1;
            pool.deallocate(idx);
            assert(!pool.is_live(idx));
        }

        // Block 1 (64..127) remains untouched
        for (uint32_t i = 64; i < 128; ++i)
        {
            assert(pool.is_live(i));
            assert(pool.get<0>(i) == 20 + (i - 64));
            assert(pool.get<1>(i) == 3000ULL + (i - 64));
        }

        // Allocating a third level reuses recycled block 0 (0..63) without overflowing 128 capacity
        uint32_t prev_c = pool.INVALID_IDX;
        for (uint32_t i = 0; i < 64; ++i)
        {
            prev_c = pool.allocate(prev_c, 30 + i, 4000ULL + i);
            assert(prev_c == i);
            assert(pool.get<0>(prev_c) == 30 + i);
            assert(pool.get<1>(prev_c) == 4000ULL + i);
        }
    }

    // 3. Non-trivial destructor runs only for live elements on deallocate and ~OrderPool()
    assert(TrackedPoolMeta::live_instances == 0);
    {
        BlockPool<256,64,uint32_t, TrackedPoolMeta> pool;
        uint32_t prev = pool.INVALID_IDX;

        for (uint32_t i = 0; i < 100; ++i)
        {
            prev = pool.allocate(prev, i + 1, 5000ULL + i);
        }
        assert(TrackedPoolMeta::live_instances == 100);

        for (uint32_t i = 0; i < 40; ++i)
        {
            pool.deallocate(i * 2);
        }
        assert(TrackedPoolMeta::live_instances == 60);
    }
    assert(TrackedPoolMeta::live_instances == 0);

    std::println("[PASS] OrderPool suite");
}

void test_spill_book()
{
    test_order_pool_suite();

    test_spill_book_suite<uint64_t, QuoteData64, std::less<>>("SpillBook<uint64_t, QuoteData64, std::less<>>");
    test_spill_book_suite<uint32_t, QuoteData32, std::less<>>("SpillBook<uint32_t, QuoteData32, std::less<>>");
    test_spill_book_suite<uint32_t, QuoteData64, std::less<>>("SpillBook<uint32_t, QuoteData64, std::less<>>");
    test_spill_book_suite<uint64_t, QuoteData32, std::less<>>("SpillBook<uint64_t, QuoteData32, std::less<>>");

    test_spill_book_suite<uint64_t, QuoteData64, std::greater<>>("SpillBook<uint64_t, QuoteData64, std::greater<>>");
    test_spill_book_suite<uint32_t, QuoteData32, std::greater<>>("SpillBook<uint32_t, QuoteData32, std::greater<>>");
    test_spill_book_suite<uint32_t, QuoteData64, std::greater<>>("SpillBook<uint32_t, QuoteData64, std::greater<>>");
    test_spill_book_suite<uint64_t, QuoteData32, std::greater<>>("SpillBook<uint64_t, QuoteData32, std::greater<>>");

    test_shared_pool_both_sides<uint64_t, QuoteData64>("SharedPool<uint64_t, QuoteData64>");
    test_shared_pool_both_sides<uint32_t, QuoteData32>("SharedPool<uint32_t, QuoteData32>");
    test_shared_pool_both_sides<uint32_t, QuoteData64>("SharedPool<uint32_t, QuoteData64>");
    test_shared_pool_both_sides<uint64_t, QuoteData32>("SharedPool<uint64_t, QuoteData32>");
}
