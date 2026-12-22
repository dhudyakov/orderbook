#pragma once

#include <functional>
#include <algorithm>
#include "book.hpp"

template <
    std::unsigned_integral PriceT,
    PriceT TICK_SIZE,
    uint32_t TOP_CAPACITY>
    requires (FastSimdElem<PriceT> &&
              TICK_SIZE >= 1 &&
              (TICK_SIZE << 6) < (1ULL << 52) &&
              TOP_CAPACITY >= 1)
class Level2BookBuilder
{
public:

    struct LevelData
    {
        uint32_t qty = 0;
        uint32_t order_count = 0;

        constexpr bool operator==(const LevelData &) const = default;
    };

    using Pool = BucketPool<1024*1024, PriceT, LevelData>;


    using AskBook = Book<Pool, TICK_SIZE, TOP_CAPACITY, std::less<void>>;
    using BidBook = Book<Pool, TICK_SIZE, TOP_CAPACITY, std::greater<void>>;



private:
    Pool pool;
    AskBook asks{pool};
    BidBook bids{pool};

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
        bool level_empty = false;
        asks.update(price, [&](LevelData &cur)
        {
            cur.qty         = cur.qty + qty_delta;
            cur.order_count = cur.order_count + count_delta;
            level_empty     = cur.qty == 0; 
        });
        if (level_empty)
            asks.remove(price);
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
        bool level_empty = false;
        bids.update(price, [&](LevelData &cur)
        {
            cur.qty         = cur.qty + qty_delta;
            cur.order_count = cur.order_count + count_delta;
            level_empty     =  cur.qty == 0; 
        });
        if (level_empty)
            bids.remove(price);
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
