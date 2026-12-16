#pragma once

#include <cassert>
#include <map>
#include <random>
#include <iterator>
#include <vector>
#include <algorithm>
#include <print>
#include "../book.hpp"


template <typename PriceT, typename LevelData, uint32_t TOP_CAP, typename Compare>
void test_book_suite(const char *label)
{
    constexpr uint32_t MAX_BUCKETS = 256;
    using OrderBook = Book<PriceT, LevelData, TOP_CAP, MAX_BUCKETS, Compare>;

    typename OrderBook::Pool pool;
    OrderBook book(pool);
    assert(book.empty());

    std::map<PriceT, LevelData, Compare> ref;
    std::mt19937_64 rng(99);

    auto make_data = [](uint32_t seed) -> LevelData
    {
        if constexpr (sizeof(LevelData) == 4)
            return QuoteData32{seed};
        else
            return QuoteData64{seed, 1 + (seed % 7)};
    };

    auto verify_book = [&]()
    {
        assert(book.empty() == ref.empty());
        if (ref.empty())
            return;

        assert(book.best_price() == ref.begin()->first);
        assert(book.best_data() == ref.begin()->second);

        auto it = ref.begin();
        for (uint32_t i = 0; i < book.get_top().count(); ++i, ++it)
        {
            PriceT got_p = book.get_top().template get<0>(i);
            LevelData got_d = book.get_top().template get<1>(i);
            if (got_p != it->first || got_d != it->second)
            {
                assert(false);
            }
        }

        if (!book.get_spill().empty() && !book.get_top().is_empty())
        {
            PriceT worst_top = book.get_top().template get<0>(book.get_top().count() - 1);
            assert(Compare{}(worst_top, book.get_spill().best_price()));
        }
    };

    // 1. Mixed insert / repeated update / upsert / insert_or_update across TopOfBook and SpillBook
    for (uint32_t step = 0; step < 2000; ++step)
    {
        PriceT p = static_cast<PriceT>(100 + (rng() % 2000));
        LevelData d = make_data(10 + step);

        if (step % 4 == 0)
        {
            bool existed = ref.contains(p);
            LevelData prev = existed ? ref[p] : LevelData{};
            book.insert_or_update(p, [&](LevelData &cur) noexcept
            {
                if (existed) {
                    assert(cur == prev);
                } else {
                    assert(cur == LevelData{});
                }
                cur = d; 
            });
            ref[p] = d;
        }
        else if (ref.contains(p))
        {
            book.update(p, [&](LevelData &cur) noexcept { cur = d; });
            ref[p] = d;
            LevelData d2 = make_data(50000 + step);
            book.update(p, [&](LevelData &cur) noexcept { cur = d2; });
            ref[p] = d2;
        }
        else
        {
            book.update(p, [&](LevelData &) noexcept -> bool
            {
                assert(false && "book.update must not invoke callback on missing price");
                return false; 
            });
            book.remove(p);
            verify_book();

            if (step % 2 == 0)
            {
                book.insert(p, d);
                ref[p] = d;
            }
            else
            {
                book.insert_or_update(p, [&](LevelData &cur) noexcept { cur = d; });
                ref[p] = d;
            }
        }
        verify_book();
    }

    // 2. Depth-indexed update_at / insert_at / remove_at
    {
        auto it = ref.begin();
        std::advance(it, 3);
        PriceT p3 = it->first;
        LevelData d3 = make_data(88888);
        book.update_at(3, p3, [&](LevelData &cur) noexcept { cur = d3; });
        ref[p3] = d3;
        verify_book();

        constexpr bool IS_ASK = Compare{}(0ULL, 1ULL);
        PriceT new_p = IS_ASK ? static_cast<PriceT>(ref.begin()->first - 1)
                              : static_cast<PriceT>(ref.begin()->first + 1);

        LevelData new_d = make_data(99999);
        book.insert_at(0, new_p, new_d);
        ref[new_p] = new_d;
        verify_book();

        book.remove_at(0, new_p);
        ref.erase(new_p);
        verify_book();
    }

    // 3. Random deletions triggering refills from SpillBook until completely empty
    std::vector<PriceT> keys;
    for (const auto &[p, _] : ref)
        keys.push_back(p);
    std::shuffle(keys.begin(), keys.end(), rng);

    for (PriceT p : keys)
    {
        book.remove(p);
        ref.erase(p);
        verify_book();
    }

    // 4. Boundary churn: fill TopOfBook, push down via repeated best-price inserts, then sweep best-price removes
    for (uint32_t i = 0; i < TOP_CAP + 30; ++i)
    {
        PriceT p = Compare{}(0ULL, 1ULL) ? static_cast<PriceT>((100 - i) << 6)
                                         : static_cast<PriceT>((20 + i) << 6);
        LevelData d = make_data(70000 + i);
        book.insert(p, d);
        ref[p] = d;
        verify_book();
    }
    while (!ref.empty())
    {
        PriceT best = ref.begin()->first;
        book.remove(best);
        ref.erase(best);
        verify_book();
    }
    assert(book.empty());

    // 5. Dense single-bucket spill: all elements in one 64-tick bucket (1024..1087)
    for (uint32_t i = 0; i < TOP_CAP + 20; ++i)
    {
        PriceT p = Compare{}(0ULL, 1ULL) ? static_cast<PriceT>(1024 + (TOP_CAP + 20 - 1 - i))
                                         : static_cast<PriceT>(1024 + i);
        LevelData d = make_data(80000 + i);
        book.insert_or_update(p, [&](LevelData &cur) noexcept { cur = d; });
        ref[p] = d;
        verify_book();
    }
    // Probe an unoccupied slot (1085) inside that exact same active bucket (1024..1087)
    {
        PriceT unused_in_bucket = static_cast<PriceT>(1085);
        assert(!ref.contains(unused_in_bucket));
        book.update(unused_in_bucket, [&](LevelData &) noexcept -> bool
        {
            assert(false && "book.update must not invoke callback on unoccupied slot in active spill bucket");
            return false; 
        });
        book.remove(unused_in_bucket);
        verify_book();
    }
    while (!ref.empty())
    {
        PriceT best = ref.begin()->first;
        book.remove_at(0, best);
        ref.erase(best);
        verify_book();
    }
    assert(book.empty());

    std::println("[PASS] {}", label);
}

void test_book()
{
    test_book_suite<uint64_t, QuoteData64, 24, std::less<>>("Book<uint64_t, QuoteData64, 24, 256, std::less<>>");
    test_book_suite<uint32_t, QuoteData32, 32, std::less<>>("Book<uint32_t, QuoteData32, 32, 256, std::less<>>");
    test_book_suite<uint32_t, QuoteData64, 32, std::less<>>("Book<uint32_t, QuoteData64, 32, 256, std::less<>>");
    test_book_suite<uint64_t, QuoteData32, 24, std::less<>>("Book<uint64_t, QuoteData32, 24, 256, std::less<>>");

    test_book_suite<uint64_t, QuoteData64, 24, std::greater<>>("Book<uint64_t, QuoteData64, 24, 256, std::greater<>>");
    test_book_suite<uint32_t, QuoteData32, 32, std::greater<>>("Book<uint32_t, QuoteData32, 32, 256, std::greater<>>");
    test_book_suite<uint32_t, QuoteData64, 32, std::greater<>>("Book<uint32_t, QuoteData64, 32, 256, std::greater<>>");
    test_book_suite<uint64_t, QuoteData32, 24, std::greater<>>("Book<uint64_t, QuoteData32, 24, 256, std::greater<>>");
}
