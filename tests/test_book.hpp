#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <format>
#include <iterator>
#include <limits>
#include <map>
#include <meta>
#include <print>
#include <random>
#include <string_view>
#include <vector>

#include "../book.hpp"

namespace test_bk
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

template <typename PriceT, PriceT TICK_SIZE, typename LevelData, uint32_t TOP_CAP, typename Compare>
void test_book_suite(const char *label)
{
    using Pool = BucketPool<256, PriceT, LevelData>;
    using OrderBook = Book<Pool, TICK_SIZE, TOP_CAP, Compare>;

    Pool pool;
    OrderBook book(pool);
    assert(book.empty());

    std::map<PriceT, LevelData, Compare> ref;
    std::mt19937_64 rng(99);
    constexpr bool IS_ASK = Compare{}(0ULL, 1ULL);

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
                assert(false);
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
        PriceT p = static_cast<PriceT>((100 + (rng() % 2000)) * TICK_SIZE);
        LevelData d = make_data(10 + step);

        if (step % 4 == 0)
        {
            bool existed = ref.contains(p);
            LevelData prev = existed ? ref[p] : LevelData{};
            book.insert_or_update(p, [&](LevelData &cur) noexcept
            {
                if (existed)
                    assert(cur == prev);
                else
                    assert(cur == LevelData{});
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

        PriceT new_p = IS_ASK ? static_cast<PriceT>(ref.begin()->first - TICK_SIZE)
                              : static_cast<PriceT>(ref.begin()->first + TICK_SIZE);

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

    // 4. Boundary churn: fill TopOfBook, push down via repeated best-price inserts, then remove best-price
    for (uint32_t i = 0; i < TOP_CAP + 30; ++i)
    {
        PriceT p = IS_ASK ? static_cast<PriceT>((100 - i) * (TICK_SIZE << 6))
                          : static_cast<PriceT>((20 + i) * (TICK_SIZE << 6));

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
        PriceT bucket_start = 16 * (TICK_SIZE << 6);
        PriceT p = IS_ASK ? static_cast<PriceT>(bucket_start + (TOP_CAP + 20 - 1 - i) * TICK_SIZE)
                          : static_cast<PriceT>(bucket_start + i * TICK_SIZE);

        LevelData d = make_data(80000 + i);
        book.insert_or_update(p, [&](LevelData &cur) noexcept { cur = d; });
        ref[p] = d;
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

    // 6. sweep(): empty book, tight limit_price, partial top-only sweep, deep top+spill sweep, and clear()
    {
        constexpr uint32_t REAL_TOP_CAP = [: find_member(^^OrderBook, "TOP_CAPACITY") :];
        constexpr uint32_t TOTAL_LEVELS = REAL_TOP_CAP + 40;

        // 6a. Empty book sweep is a no-op
        book.sweep(static_cast<PriceT>(1000 * TICK_SIZE), [](PriceT, LevelData &) -> std::pair<bool, bool>
        {
            assert(false && "sweep must not invoke callback on empty book");
            return {false, false};
        });

        // Populate TOP_CAPACITY + 40 levels so both top and spill are active
        for (uint32_t i = 0; i < TOTAL_LEVELS; ++i)
        {
            PriceT p = IS_ASK ? static_cast<PriceT>((100 + i * 3) * TICK_SIZE)
                              : static_cast<PriceT>((100 + (TOTAL_LEVELS - 1 - i) * 3) * TICK_SIZE);
            LevelData d = make_data(90000 + i);
            book.insert(p, d);
            ref[p] = d;
        }
        verify_book();
        assert(!book.get_spill().empty());
        assert(book.is_top(ref.begin()->first));
        assert(!book.is_top(book.get_spill().best_price()));

        // 6b. Tight limit_price better than best_price stops immediately
        PriceT tight_limit = IS_ASK ? static_cast<PriceT>(ref.begin()->first - TICK_SIZE)
                                    : static_cast<PriceT>(ref.begin()->first + TICK_SIZE);
        book.sweep(tight_limit, [](PriceT, LevelData &) -> std::pair<bool, bool>
        {
            assert(false && "sweep must stop when comp(limit_price, best_p)");
            return {false, false};
        });
        verify_book();

        PriceT wide_limit = IS_ASK ? std::numeric_limits<PriceT>::max() : PriceT{0};

        // 6c. Partial top-only sweep (swept < top.count(), stops at 4th level inside top)
        {
            uint32_t visited = 0;
            book.sweep(wide_limit, [&](PriceT p, LevelData &cur) -> std::pair<bool, bool>
            {
                auto it = ref.begin();
                assert(it != ref.end());
                assert(p == it->first);
                assert(cur == it->second);

                ++visited;
                if (visited <= 3)
                {
                    ref.erase(it);
                    return {true, true};
                }

                LevelData partial = make_data(111111);
                cur = partial;
                it->second = partial;
                return {false, false};
            });
            assert(visited == 4);
            verify_book();
        }

        // 6d. Deep sweep consuming ALL remaining top levels + 15 spill levels, partially consuming the 16th spill level
        {
            const uint32_t target_full = book.get_top().count() + 15;
            uint32_t visited = 0;

            book.sweep(wide_limit, [&](PriceT p, LevelData &cur) -> std::pair<bool, bool>
            {
                auto it = ref.begin();
                assert(it != ref.end());
                assert(p == it->first);
                assert(cur == it->second);

                ++visited;
                if (visited <= target_full)
                {
                    ref.erase(it);
                    return {true, true};
                }

                LevelData partial = make_data(123456);
                cur = partial;
                it->second = partial;
                return {false, false};
            });

            assert(visited == target_full + 1);
            verify_book();
        }

        // 6e. Sweep all remaining levels up to worst price in ref
        PriceT worst_p = ref.rbegin()->first;
        book.sweep(worst_p, [&](PriceT p, LevelData &cur) -> std::pair<bool, bool>
        {
            auto it = ref.begin();
            assert(it != ref.end());
            assert(p == it->first);
            assert(cur == it->second);
            ref.erase(it);
            return {true, true};
        });

        assert(ref.empty());
        assert(book.empty());
        assert(pool.empty());

        // 6f. clear() resets both top and spill cleanly
        for (uint32_t i = 0; i < REAL_TOP_CAP + 10; ++i)
            book.insert(static_cast<PriceT>((200 + i * 5) * TICK_SIZE), make_data(5000 + i));
        assert(!book.empty() && !book.get_spill().empty());
        book.clear();
        assert(book.empty() && book.get_spill().empty() && pool.empty());
    }

    std::println("[PASS] {}", label);
}

template <typename PriceT, typename LevelData, uint32_t MIN_LEVELS, typename Compare>
void run_book_ticks(std::string_view base_label)
{
    auto exchange_ticks = []() consteval
    {
        if constexpr (sizeof(PriceT) == 4)
        {
            return std::array
            {
                1U, 5U, 10U, 50U, 100U, 500U, 1000U
            };
        }
        if constexpr (sizeof(PriceT) == 8)
        {
            return std::array
            {
                1ULL, 100ULL, 100'000ULL, 500'000ULL, 1'000'000ULL,
                2'500'000ULL, 5'000'000ULL, 7'812'500ULL, 10'000'000ULL,
                12'500'000ULL, 15'625'000ULL, 31'250'000ULL, 50'000'000ULL,
                100'000'000ULL, 250'000'000ULL, 500'000'000ULL, 1'000'000'000ULL
            };
        }
    };

    template for (constexpr PriceT TICK : exchange_ticks())
    {
        auto label = std::format("{} [min_levels={}, tick={}]", base_label, MIN_LEVELS, TICK);
        test_book_suite<PriceT, TICK, LevelData, MIN_LEVELS, Compare>(label.c_str());
    }
}

} // namespace test_bk

inline void test_book()
{
    using namespace test_bk;

    template for (constexpr uint32_t M : std::array{1U, 7U, 15U, 24U, 32U})
    {
        auto label = std::format("Book<uint32_t, QuoteData64, min_levels={}, std::less<>>", M);
        test_book_suite<uint32_t, 1U, QuoteData64, M, std::less<>>(label.c_str());
    }

    template for (constexpr auto comp_r : std::array{^^std::less<>, ^^std::greater<>})
    {
        template for (constexpr auto price_r : std::array{^^uint64_t, ^^uint32_t})
        {
            template for (constexpr auto data_r : std::array{^^QuoteData64, ^^QuoteData32})
            {
                using PriceT    = typename [: price_r :];
                using LevelData = typename [: data_r :];
                using Compare   = typename [: comp_r :];

                auto label = std::format(
                    "Book<{}, {}, 16, {}>",
                    std::meta::display_string_of(price_r),
                    std::meta::display_string_of(data_r),
                    std::meta::display_string_of(comp_r));

                run_book_ticks<PriceT, LevelData, 16, Compare>(label);
            }
        }
    }
}
