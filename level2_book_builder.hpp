#pragma once

#include <functional>
#include <algorithm>
#include "book.hpp"



template <
    std::unsigned_integral PriceT,
    PriceT TICK_SIZE,
    size_t MIN_LEVELS,
    size_t MAX_LEVELS>
    requires (FastSimdElem<PriceT> &&
              TICK_SIZE >= 1 &&
              (TICK_SIZE << 6) < (1ULL << 52) &&
              MIN_LEVELS >= 1 &&
              MAX_LEVELS >= MIN_LEVELS)
class Level2BookBuilder
{
public:
    struct LevelData
    {
        uint32_t qty = 0;
        uint32_t order_count = 0;

        constexpr bool operator==(const LevelData &) const = default;
    };

    using Pool    = BucketPool<MAX_LEVELS, PriceT, LevelData>;
    using AskBook    = Book<Pool, TICK_SIZE, MIN_LEVELS, std::less<>>;
    using BidBook    = Book<Pool, TICK_SIZE, MIN_LEVELS, std::greater<>>;


private:
    Pool pool;
    AskBook asks{pool};
    BidBook bids{pool};

    template <typename BookT>
    static void apply_delta(BookT &book, PriceT price, int64_t qty_delta, int32_t count_delta)
    {
        auto [pos, _] = book.get_top().find(price, typename BookT::CompareType{});
        bool level_empty = false;
        book.update_at(pos, price, [&](LevelData &cur)
        {
            cur.qty         = cur.qty + qty_delta;
            cur.order_count = cur.order_count + count_delta;
            level_empty     = (cur.qty == 0);
        });
        if (level_empty) [[unlikely]]
            book.remove_at(pos, price);
    }

public:
    Level2BookBuilder() = default;
    Level2BookBuilder(const Level2BookBuilder &) = delete;
    Level2BookBuilder &operator=(const Level2BookBuilder &) = delete;

    void on_ask_insert(PriceT price, uint32_t qty, uint32_t order_count = 1)
    {
        asks.insert(price, LevelData{qty, order_count});
    }

    void on_ask_update(PriceT price, uint32_t qty, uint32_t order_count = 1)
    {
        asks.update(price, [&](LevelData &cur)
        {
            cur = LevelData{qty, order_count};
        });
    }

    void on_ask_delta(PriceT price, int64_t qty_delta, int32_t count_delta = 0)
    {
        apply_delta(asks, price, qty_delta, count_delta);
    }

    void on_ask_remove(PriceT price) { asks.remove(price); }

    void on_bid_insert(PriceT price, uint32_t qty, uint32_t order_count = 1)
    {
        bids.insert(price, LevelData{qty, order_count});
    }

    void on_bid_update(PriceT price, uint32_t qty, uint32_t order_count = 1)
    {
        bids.update(price, [&](LevelData &cur){ cur = LevelData{qty, order_count}; });
    }

    void on_bid_delta(PriceT price, int64_t qty_delta, int32_t count_delta = 0)
    {
        apply_delta(bids, price, qty_delta, count_delta);
    }

    void on_bid_remove(PriceT price) { bids.remove(price); }

    void on_ask_insert_at(uint32_t level_idx, PriceT price, uint32_t qty, uint32_t order_count = 1)
    {
        asks.insert_at(level_idx, price, LevelData{qty, order_count});
    }

    void on_ask_update_at(uint32_t level_idx, PriceT price, uint32_t qty, uint32_t order_count = 1)
    {
        asks.update_at(level_idx, price, [&](LevelData &cur) { cur = LevelData{qty, order_count}; });
    }

    void on_ask_remove_at(uint32_t level_idx, PriceT price) { asks.remove_at(level_idx, price); }

    void on_bid_insert_at(uint32_t level_idx, PriceT price, uint32_t qty, uint32_t order_count = 1)
    {
        bids.insert_at(level_idx, price, LevelData{qty, order_count});
    }

    void on_bid_update_at(uint32_t level_idx, PriceT price, uint32_t qty, uint32_t order_count = 1)
    {
        bids.update_at(level_idx, price, [&](LevelData &cur) { cur = LevelData{qty, order_count}; });
    }

    void on_bid_remove_at(uint32_t level_idx, PriceT price) { bids.remove_at(level_idx, price); }


    bool empty() const { return asks.empty() && bids.empty(); }
    bool asks_empty() const { return asks.empty(); }
    bool bids_empty() const { return bids.empty(); }
    bool has_two_sided_quote() const { return !asks.empty() && !bids.empty(); }

    PriceT best_ask_price() const { return asks.best_price(); }
    LevelData best_ask_data() const { return asks.best_data(); }

    PriceT best_bid_price() const { return bids.best_price(); }
    LevelData best_bid_data() const { return bids.best_data(); }

    bool is_crossed() const
    {
        return has_two_sided_quote() && (bids.best_price() >= asks.best_price());
    }

    PriceT spread() const
    {
        return asks.best_price() - bids.best_price();
    }

    double mid_price() const
    {
        return 0.5 * (double(bids.best_price()) + double(asks.best_price()));
    }
};
