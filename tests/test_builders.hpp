#pragma once

#include <cassert>
#include <map>
#include <random>
#include <set>
#include <vector>
#include <deque>
#include <utility>
#include <algorithm>
#include "../level2_book_builder.hpp"
#include "../level3_book_builder.hpp"

template <typename PriceT, PriceT TICK_SIZE = 1, uint32_t MIN_LEVELS = 8>
void test_level2_book_builder(const char *label)
{
    Level2BookBuilder<PriceT, TICK_SIZE, MIN_LEVELS, 256> builder;
    using Level2Data = decltype(builder)::LevelData;

    // 1. Empty & one-sided states
    assert(builder.empty());
    assert(builder.asks_empty());
    assert(builder.bids_empty());
    assert(!builder.has_two_sided_quote());
    assert(!builder.is_crossed());

    builder.on_bid_insert(PriceT{100}, 50, 2);
    assert(!builder.empty());
    assert(!builder.bids_empty());
    assert(builder.asks_empty());
    assert(!builder.has_two_sided_quote());
    assert(!builder.is_crossed());
    assert(builder.best_bid_price() == PriceT{100});
    assert((builder.best_bid_data() == Level2Data{50, 2}));

    builder.on_ask_insert(PriceT{105}, 80, 4);
    assert(builder.has_two_sided_quote());
    assert(!builder.is_crossed());
    assert(builder.best_ask_price() == PriceT{105});
    assert((builder.best_ask_data() == Level2Data{80, 4}));
    assert(builder.spread() == PriceT{5});
    assert(builder.mid_price() == 102.5);

    // 2. Price-based upsert, update, and delta auto-removal
    builder.on_bid_insert(PriceT{102}, 30, 1); // new best bid
    builder.on_bid_update(PriceT{100}, 75, 3); // overwrite existing bid
    assert(builder.best_bid_price() == PriceT{102});
    assert(builder.spread() == PriceT{3});

    builder.on_ask_update(PriceT{105}, 60, 3);
    assert((builder.best_ask_data() == Level2Data{60, 3}));

    // Partial fill via delta: reduces qty and order_count without deleting level
    builder.on_bid_delta(PriceT{102}, -10, -1);
    assert(builder.best_bid_price() == PriceT{102});
    assert((builder.best_bid_data() == Level2Data{20, 0}));

    // Full fill via delta: qty reaches 0 -> level automatically removed, best_bid falls back to 100
    builder.on_bid_delta(PriceT{102}, -20, 0);
    assert(builder.best_bid_price() == PriceT{100});
    assert((builder.best_bid_data() == Level2Data{75, 3}));

    // Ask delta exact depletion -> asks become empty
    builder.on_ask_delta(PriceT{105}, -60, -3);
    assert(builder.asks_empty());
    assert(!builder.has_two_sided_quote());

    // 3. Depth-indexed operations (0-based level_idx)
    builder.on_ask_insert_at(0, PriceT{104}, 40, 2);
    builder.on_ask_insert_at(1, PriceT{108}, 90, 5);
    builder.on_ask_insert_at(1, PriceT{106}, 55, 3); // insert between 104 and 108
    assert(builder.best_ask_price() == PriceT{104});

    builder.on_ask_update_at(0, PriceT{104}, 25, 1);
    assert((builder.best_ask_data() == Level2Data{25, 1}));

    builder.on_ask_remove_at(0, PriceT{104});
    assert(builder.best_ask_price() == PriceT{106});
    assert((builder.best_ask_data() == Level2Data{55, 3}));

    builder.on_bid_insert_at(0, PriceT{103}, 15, 1); // new best bid at index 0
    assert(builder.best_bid_price() == PriceT{103});
    builder.on_bid_update_at(0, PriceT{103}, 45, 2);
    assert((builder.best_bid_data() == Level2Data{45, 2}));
    builder.on_bid_remove_at(0, PriceT{103});
    assert(builder.best_bid_price() == PriceT{100});

    // 4. Crossed-book detection (best_bid >= best_ask)
    assert(!builder.is_crossed());
    builder.on_bid_insert(PriceT{106}, 10, 1); // locked book: bid == ask == 106
    assert(builder.is_crossed());
    assert(builder.spread() == PriceT{0});

    builder.on_bid_insert(PriceT{107}, 12, 1); // crossed book: bid 107 > ask 106
    assert(builder.is_crossed());

    builder.on_bid_remove(PriceT{107});
    builder.on_bid_remove(PriceT{106});
    assert(!builder.is_crossed());

    // Clean out remaining levels
    builder.on_bid_remove(PriceT{100});
    builder.on_ask_remove(PriceT{106});
    builder.on_ask_remove(PriceT{108});
    assert(builder.empty());

    // 5. Randomized two-sided fuzz test with spills & refills against std::map oracle
    std::map<PriceT, Level2Data, std::greater<>> ref_bids;
    std::map<PriceT, Level2Data, std::less<>> ref_asks;
    std::mt19937_64 rng(98765);

    auto verify_top = [&]()
    {
        assert(builder.bids_empty() == ref_bids.empty());
        assert(builder.asks_empty() == ref_asks.empty());
        assert(builder.empty() == (ref_bids.empty() && ref_asks.empty()));

        if (!ref_bids.empty())
        {
            assert(builder.best_bid_price() == ref_bids.begin()->first);
            assert(builder.best_bid_data() == ref_bids.begin()->second);
        }
        if (!ref_asks.empty())
        {
            assert(builder.best_ask_price() == ref_asks.begin()->first);
            assert(builder.best_ask_data() == ref_asks.begin()->second);
        }
        if (!ref_bids.empty() && !ref_asks.empty())
        {
            bool expected_crossed = ref_bids.begin()->first >= ref_asks.begin()->first;
            assert(builder.is_crossed() == expected_crossed);
            if (!expected_crossed)
            {
                assert(builder.spread() == ref_asks.begin()->first - ref_bids.begin()->first);
            }
        }
    };

    for (uint32_t step = 0; step < 3000; ++step)
    {
        bool is_bid = (rng() & 1ULL) != 0;
        uint32_t op = rng() % 4;
        PriceT price = is_bid ? static_cast<PriceT>(1000 + (rng() % 80))
                              : static_cast<PriceT>(1050 + (rng() % 80));

        if (is_bid)
        {
            auto it = ref_bids.find(price);
            if (op == 0 && it == ref_bids.end())
            {
                uint32_t qty = 10 + (rng() % 90);
                uint32_t cnt = 1 + (rng() % 5);
                builder.on_bid_insert(price, qty, cnt);
                ref_bids.emplace(price, Level2Data{qty, cnt});
            }
            else if (op == 1)
            {
                uint32_t qty = 10 + (rng() % 90);
                uint32_t cnt = 1 + (rng() % 5);
                if (ref_bids.contains(price))
                    builder.on_bid_update(price, qty, cnt);
                else
                    builder.on_bid_insert(price, qty, cnt);
                ref_bids[price] = Level2Data{qty, cnt};
            }
            else if (op == 2 && it != ref_bids.end())
            {
                int64_t d_qty = (rng() % 2 == 0) ? -int64_t(it->second.qty) : 15;
                int32_t d_cnt = (d_qty < 0) ? -int32_t(it->second.order_count) : 1;
                builder.on_bid_delta(price, d_qty, d_cnt);
                if (int64_t(it->second.qty) + d_qty <= 0)
                {
                    ref_bids.erase(it);
                }
                else
                {
                    it->second.qty += d_qty;
                    it->second.order_count += d_cnt;
                }
            }
            else if (op == 3 && it != ref_bids.end())
            {
                builder.on_bid_remove(price);
                ref_bids.erase(it);
            }
        }
        else
        {
            auto it = ref_asks.find(price);
            if (op == 0 && it == ref_asks.end())
            {
                uint32_t qty = 10 + (rng() % 90);
                uint32_t cnt = 1 + (rng() % 5);
                builder.on_ask_insert(price, qty, cnt);
                ref_asks.emplace(price, Level2Data{qty, cnt});
            }
            else if (op == 1)
            {
                uint32_t qty = 10 + (rng() % 90);
                uint32_t cnt = 1 + (rng() % 5);
                if (ref_asks.contains(price))
                    builder.on_ask_update(price, qty, cnt);
                else
                    builder.on_ask_insert(price, qty, cnt);
                ref_asks[price] = Level2Data{qty, cnt};
            }
            else if (op == 2 && it != ref_asks.end())
            {
                int64_t d_qty = (rng() % 2 == 0) ? -int64_t(it->second.qty) : 15;
                int32_t d_cnt = (d_qty < 0) ? -int32_t(it->second.order_count) : 1;
                builder.on_ask_delta(price, d_qty, d_cnt);
                if (int64_t(it->second.qty) + d_qty <= 0)
                {
                    ref_asks.erase(it);
                }
                else
                {
                    it->second.qty += d_qty;
                    it->second.order_count += d_cnt;
                }
            }
            else if (op == 3 && it != ref_asks.end())
            {
                builder.on_ask_remove(price);
                ref_asks.erase(it);
            }
        }
        verify_top();
    }

    std::println("[PASS] {}", label);
}


struct Level3Order
{
    uint64_t order_id = 0;
    uint32_t qty = 0;

    constexpr bool operator==(const Level3Order &) const noexcept = default;
};
static_assert(ColumnElem<Level3Order>);

template <
    typename PriceT,
    PriceT TICK_SIZE = 1, 
    uint32_t MIN_LEVELS = 16>
void test_level3_book_builder(const char *label)
{
    using Builder = Level3BookBuilder<
        PriceT,
        TICK_SIZE,
        uint64_t,
        uint32_t,
        void,
        UINT64_MAX,
        UINT64_MAX - 1,
        MIN_LEVELS,
        256,
        16384>;

    Builder builder;

    assert(builder.empty());
    assert(builder.bids_empty());
    assert(builder.asks_empty());

    auto collect_orders = [&](const Level3Queue &q)
    {
        std::vector<Level3Order> out;
        builder.for_each_order(q, [&](uint64_t id, uint32_t qty)
        {
            out.push_back(Level3Order{id, qty});
        });
        return out;
    };

    constexpr uint64_t CAP = Builder::ChunkType::max_size();
    constexpr uint64_t N   = CAP * 2 + 2; // spans 3 chunks: [1..CAP], [CAP+1..2*CAP], [2*CAP+1..2*CAP+2]

    // 1. Multi-chunk FIFO order queue at a single price level
    for (uint64_t id = 1; id <= N; ++id)
    {
        builder.on_bid_add(id, PriceT{100}, uint32_t(id * 10));
    }
    assert(!builder.bids_empty());
    assert(builder.best_bid_price() == PriceT{100});

    {
        auto q = builder.best_bid_queue();
        assert(q.head != q.tail); // spanned multiple chunks
        auto orders = collect_orders(q);
        assert(orders.size() == N);
        for (uint64_t id = 1; id <= N; ++id)
        {
            assert((orders[id - 1] == Level3Order{id, uint32_t(id * 10)}));
        }
    }

    // 2. In-place modify preserves FIFO order across chunks
    builder.on_modify(CAP + 1, [](uint32_t &qty) { qty = 25; });
    {
        auto orders = collect_orders(builder.best_bid_queue());
        assert(orders.size() == N);
        assert((orders[CAP] == Level3Order{CAP + 1, 25}));
    }

    // 3. Cancel entire middle chunk ([CAP + 1 .. 2 * CAP]) -> unlinks interior chunk cleanly
    for (uint64_t id = CAP + 1; id <= CAP * 2; ++id)
    {
        builder.on_bid_cancel(id, PriceT{100});
    }
    {
        auto orders = collect_orders(builder.best_bid_queue());
        std::vector<Level3Order> expected;
        for (uint64_t id = 1; id <= CAP; ++id)
            expected.push_back(Level3Order{id, uint32_t(id * 10)});
        expected.push_back(Level3Order{CAP * 2 + 1, uint32_t((CAP * 2 + 1) * 10)});
        expected.push_back(Level3Order{CAP * 2 + 2, uint32_t((CAP * 2 + 2) * 10)});
        assert(orders == expected);
    }

    // 3b. Sparse cancels in SpillBook testing compact, merge into prev, and merge into next
    {
        constexpr uint64_t DUMMY_BASE_ID = 10000;
        constexpr uint32_t SPILL_PUSH  = MIN_LEVELS * 2;

        // Part A: Head chunk sparse cancels -> self-compacts (never merges with tail)
        for (uint32_t i = 0; i < SPILL_PUSH; ++i)
            builder.on_bid_add(DUMMY_BASE_ID + i, static_cast<PriceT>(200 + i * TICK_SIZE), 1u);

        constexpr uint64_t keep_ids[] = {1, 3, 12, 20, 29, 38, 50, 64};
        auto is_kept = [&](uint64_t id)
        {
            for (uint64_t k : keep_ids)
                if (k == id) return true;
            return false;
        };

        for (uint64_t id = 1; id <= CAP; ++id)
        {
            if (!is_kept(id))
                builder.on_bid_cancel(id, PriceT{100});
        }

        for (uint32_t i = 0; i < SPILL_PUSH; ++i)
            builder.on_bid_cancel(DUMMY_BASE_ID + i, static_cast<PriceT>(200 + i * TICK_SIZE));

        assert(builder.best_bid_price() == PriceT{100});
        {
            auto q = builder.best_bid_queue();
            assert(q.head != q.tail);
            auto orders = collect_orders(q);
            std::vector<Level3Order> expected;
            for (uint64_t id : keep_ids)
                expected.push_back(Level3Order{id, uint32_t(id * 10)});
            expected.push_back(Level3Order{CAP * 2 + 1, uint32_t((CAP * 2 + 1) * 10)});
            expected.push_back(Level3Order{CAP * 2 + 2, uint32_t((CAP * 2 + 2) * 10)});
            assert(orders == expected);
        }

        builder.on_modify(64, [](uint32_t &qty) { qty = 6400; });
        builder.on_bid_cancel(12, PriceT{100});
        {
            auto orders = collect_orders(builder.best_bid_queue());
            std::vector<Level3Order> expected;
            for (uint64_t id : keep_ids)
            {
                if (id == 12) continue;
                expected.push_back(Level3Order{id, id == 64 ? 6400u : uint32_t(id * 10)});
            }
            expected.push_back(Level3Order{CAP * 2 + 1, uint32_t((CAP * 2 + 1) * 10)});
            expected.push_back(Level3Order{CAP * 2 + 2, uint32_t((CAP * 2 + 2) * 10)});
            assert(orders == expected);
        }

        for (uint64_t id : std::array<uint64_t, 9>{1, 3, 20, 29, 38, 50, 64, CAP * 2 + 1, CAP * 2 + 2})
            builder.on_bid_cancel(id, PriceT{100});
        assert(builder.bids_empty());

        // Part B: 3-chunk queue in SpillBook -> interior Chunk 1 merges into compacted prev (Chunk 0)
        for (uint32_t i = 0; i < SPILL_PUSH; ++i)
            builder.on_bid_add(DUMMY_BASE_ID + i, static_cast<PriceT>(200 + i * TICK_SIZE), 1u);

        for (uint64_t id = 1; id <= CAP * 2 + 1; ++id)
            builder.on_bid_add(id, PriceT{100}, uint32_t(id * 10));

        // Drain Chunk 0 ([1..CAP]) to 4 orders so it self-compacts
        for (uint64_t id = 1; id <= CAP; ++id)
        {
            if (id != 2 && id != 15 && id != 40 && id != CAP)
                builder.on_bid_cancel(id, PriceT{100});
        }
        // Drain interior Chunk 1 ([CAP+1..2*CAP]) to 4 orders -> merges into prev (Chunk 0)
        for (uint64_t id = CAP + 1; id <= CAP * 2; ++id)
        {
            if (id != CAP + 1 && id != CAP + 10 && id != CAP + 30 && id != CAP * 2)
                builder.on_bid_cancel(id, PriceT{100});
        }

        for (uint32_t i = 0; i < SPILL_PUSH; ++i)
            builder.on_bid_cancel(DUMMY_BASE_ID + i, static_cast<PriceT>(200 + i * TICK_SIZE));

        assert(builder.best_bid_price() == PriceT{100});
        {
            auto q = builder.best_bid_queue();
            assert(q.head != q.tail);
            auto orders = collect_orders(q);
            std::vector<Level3Order> expected{
                {2, 20}, {15, 150}, {40, 400}, {CAP, uint32_t(CAP * 10)},
                {CAP + 1, uint32_t((CAP + 1) * 10)}, {CAP + 10, uint32_t((CAP + 10) * 10)},
                {CAP + 30, uint32_t((CAP + 30) * 10)}, {CAP * 2, uint32_t((CAP * 2) * 10)},
                {CAP * 2 + 1, uint32_t((CAP * 2 + 1) * 10)},
            };
            assert(orders == expected);
        }

        builder.on_modify(CAP + 30, [](uint32_t &qty) { qty = 7777; });
        for (uint64_t id : std::array<uint64_t, 9>{2, 15, 40, CAP, CAP + 1, CAP + 10, CAP + 30, CAP * 2, CAP * 2 + 1})
            builder.on_bid_cancel(id, PriceT{100});
        assert(builder.bids_empty());

        // Part C: 4-chunk queue in SpillBook -> prev full, interior Chunk 1 absorbs interior Chunk 2 (tail Chunk 3 untouched)
        for (uint32_t i = 0; i < SPILL_PUSH; ++i)
            builder.on_bid_add(DUMMY_BASE_ID + i, static_cast<PriceT>(200 + i * TICK_SIZE), 1u);

        for (uint64_t id = 1; id <= CAP * 3 + 1; ++id)
            builder.on_bid_add(id, PriceT{100}, uint32_t(id * 10));

        // Drain interior Chunk 2 ([2*CAP+1..3*CAP]) to 4 orders so it self-compacts
        for (uint64_t id = CAP * 2 + 1; id <= CAP * 3; ++id)
        {
            if (id != CAP * 2 + 2 && id != CAP * 2 + 20 && id != CAP * 2 + 50 && id != CAP * 3)
                builder.on_bid_cancel(id, PriceT{100});
        }
        // Drain interior Chunk 1 ([CAP+1..2*CAP]) to 4 orders -> prev (Chunk 0) is full, so absorbs Chunk 2
        for (uint64_t id = CAP + 1; id <= CAP * 2; ++id)
        {
            if (id != CAP + 3 && id != CAP + 15 && id != CAP + 45 && id != CAP * 2)
                builder.on_bid_cancel(id, PriceT{100});
        }

        for (uint32_t i = 0; i < SPILL_PUSH; ++i)
            builder.on_bid_cancel(DUMMY_BASE_ID + i, static_cast<PriceT>(200 + i * TICK_SIZE));

        assert(builder.best_bid_price() == PriceT{100});
        {
            auto q = builder.best_bid_queue();
            assert(q.head != q.tail);
            auto orders = collect_orders(q);
            std::vector<Level3Order> expected;
            for (uint64_t id = 1; id <= CAP; ++id)
                expected.push_back(Level3Order{id, uint32_t(id * 10)});
            expected.push_back(Level3Order{CAP + 3, uint32_t((CAP + 3) * 10)});
            expected.push_back(Level3Order{CAP + 15, uint32_t((CAP + 15) * 10)});
            expected.push_back(Level3Order{CAP + 45, uint32_t((CAP + 45) * 10)});
            expected.push_back(Level3Order{CAP * 2, uint32_t((CAP * 2) * 10)});
            expected.push_back(Level3Order{CAP * 2 + 2, uint32_t((CAP * 2 + 2) * 10)});
            expected.push_back(Level3Order{CAP * 2 + 20, uint32_t((CAP * 2 + 20) * 10)});
            expected.push_back(Level3Order{CAP * 2 + 50, uint32_t((CAP * 2 + 50) * 10)});
            expected.push_back(Level3Order{CAP * 3, uint32_t((CAP * 3) * 10)});
            expected.push_back(Level3Order{CAP * 3 + 1, uint32_t((CAP * 3 + 1) * 10)});
            assert(orders == expected);
        }

        builder.on_modify(CAP + 45, [](uint32_t &qty) { qty = 8888; });
        builder.on_bid_cancel(CAP + 45, PriceT{100});
        for (uint64_t id = 1; id <= CAP; ++id)
            builder.on_bid_cancel(id, PriceT{100});
        for (uint64_t id : std::array<uint64_t, 8>{CAP + 3, CAP + 15, CAP * 2, CAP * 2 + 2, CAP * 2 + 20, CAP * 2 + 50, CAP * 3, CAP * 3 + 1})
            builder.on_bid_cancel(id, PriceT{100});
        assert(builder.bids_empty());

        // Restore [1..CAP] + [2*CAP+1, 2*CAP+2] so section 4 continues with exact expected state
        for (uint64_t id = 1; id <= CAP; ++id)
            builder.on_bid_add(id, PriceT{100}, uint32_t(id * 10));
        builder.on_bid_add(CAP * 2 + 1, PriceT{100}, uint32_t((CAP * 2 + 1) * 10));
        builder.on_bid_add(CAP * 2 + 2, PriceT{100}, uint32_t((CAP * 2 + 2) * 10));
    }

    // 4. Replace order 2 to new best bid 102, then replace order 1 to back of 100
    builder.on_bid_replace(2, PriceT{100}, PriceT{102}, 200u);
    assert(builder.best_bid_price() == PriceT{102});
    assert((collect_orders(builder.best_bid_queue()) == std::vector<Level3Order>{{2, 200}}));

    builder.on_bid_replace(1, PriceT{100}, PriceT{100}, 15u);
    builder.on_bid_cancel(2, PriceT{102}); // empties 102 -> best bid reverts to 100
    assert(builder.best_bid_price() == PriceT{100});
    {
        auto orders = collect_orders(builder.best_bid_queue());
        std::vector<Level3Order> expected;
        for (uint64_t id = 3; id <= CAP; ++id)
            expected.push_back(Level3Order{id, uint32_t(id * 10)});
        expected.push_back(Level3Order{CAP * 2 + 1, uint32_t((CAP * 2 + 1) * 10)});
        expected.push_back(Level3Order{CAP * 2 + 2, uint32_t((CAP * 2 + 2) * 10)});
        expected.push_back(Level3Order{1, 15u});
        assert(orders == expected);
    }

    // Cancel remaining bid orders -> bids become empty
    for (uint64_t id = 3; id <= CAP; ++id)
        builder.on_bid_cancel(id, PriceT{100});
    builder.on_bid_cancel(CAP * 2 + 1, PriceT{100});
    builder.on_bid_cancel(CAP * 2 + 2, PriceT{100});
    builder.on_bid_cancel(1, PriceT{100});
    assert(builder.bids_empty());

    // 5. Ask add, modify, replace, and cancel
    builder.on_ask_add(101, PriceT{105}, 50u);
    builder.on_ask_add(102, PriceT{104}, 40u);
    assert(builder.best_ask_price() == PriceT{104});
    builder.on_modify(102, [](uint32_t &qty) { qty = 35; });
    assert((collect_orders(builder.best_ask_queue()) == std::vector<Level3Order>{{102, 35}}));
    builder.on_ask_replace(102, PriceT{104}, PriceT{105}, 60u);
    assert(builder.best_ask_price() == PriceT{105});
    assert((collect_orders(builder.best_ask_queue()) == std::vector<Level3Order>{{101, 50}, {102, 60}}));
    builder.on_ask_cancel(101, PriceT{105});
    builder.on_ask_cancel(102, PriceT{105});
    assert(builder.empty());

    // 6. Randomized fuzz test forcing chunk splits, unlinks, compactions, and Book spill/refill transitions
    struct OracleOrder
    {
        PriceT price;
        uint32_t qty;
        bool is_bid;
    };

    std::unordered_map<uint64_t, OracleOrder> oracle_orders;
    std::map<PriceT, std::deque<Level3Order>, std::greater<>> ref_bids;
    std::map<PriceT, std::deque<Level3Order>, std::less<>> ref_asks;
    std::vector<uint64_t> live_ids;
    std::mt19937_64 rng(20261212);
    uint64_t next_id = 1;

    auto erase_from_deque = [](auto &book_map, PriceT price, uint64_t id)
    {
        auto &dq = book_map[price];
        auto it = std::find_if(dq.begin(), dq.end(), [&](const Level3Order &o) { return o.order_id == id; });
        assert(it != dq.end());
        dq.erase(it);
        if (dq.empty())
            book_map.erase(price);
    };

    auto verify_state = [&]()
    {
        assert(builder.bids_empty() == ref_bids.empty());
        assert(builder.asks_empty() == ref_asks.empty());
        if (!ref_bids.empty())
        {
            assert(builder.best_bid_price() == ref_bids.begin()->first);
            auto actual = collect_orders(builder.best_bid_queue());
            std::vector<Level3Order> expected(ref_bids.begin()->second.begin(), ref_bids.begin()->second.end());
            assert(actual == expected);
        }
        if (!ref_asks.empty())
        {
            assert(builder.best_ask_price() == ref_asks.begin()->first);
            auto actual = collect_orders(builder.best_ask_queue());
            std::vector<Level3Order> expected(ref_asks.begin()->second.begin(), ref_asks.begin()->second.end());
            assert(actual == expected);
        }
    };

    for (uint32_t step = 0; step < 8000; ++step)
    {
        uint32_t action = rng() % 4;
        if (action == 0 || live_ids.empty())
        {
            bool is_bid = (rng() & 1ULL) != 0;
            PriceT price = is_bid ? static_cast<PriceT>(1000 + (rng() % 30) * TICK_SIZE)
                                  : static_cast<PriceT>(2000 + (rng() % 30) * TICK_SIZE);
            uint32_t qty = 10 + (rng() % 90);
            uint64_t id = next_id++;

            if (is_bid)
            {
                builder.on_bid_add(id, price, qty);
                ref_bids[price].push_back(Level3Order{id, qty});
            }
            else
            {
                builder.on_ask_add(id, price, qty);
                ref_asks[price].push_back(Level3Order{id, qty});
            }
            oracle_orders.emplace(id, OracleOrder{price, qty, is_bid});
            live_ids.push_back(id);
        }
        else if (action == 1)
        {
            uint64_t id = live_ids[rng() % live_ids.size()];
            auto &info = oracle_orders[id];
            uint32_t next_qty = 1 + (rng() % 100);
            info.qty = next_qty;

            builder.on_modify(id, [&](uint32_t &qty) { qty = next_qty; });
            auto &dq = info.is_bid ? ref_bids[info.price] : ref_asks[info.price];
            auto it = std::find_if(dq.begin(), dq.end(), [&](const Level3Order &o) { return o.order_id == id; });
            it->qty = next_qty;
        }
        else if (action == 2)
        {
            uint64_t id = live_ids[rng() % live_ids.size()];
            auto &info = oracle_orders[id];
            PriceT old_price = info.price;
            PriceT new_price = info.is_bid ? static_cast<PriceT>(1000 + (rng() % 3) * TICK_SIZE)
                                           : static_cast<PriceT>(2000 + (rng() % 3) * TICK_SIZE);
            uint32_t new_qty = 10 + (rng() % 90);

            if (info.is_bid)
                builder.on_bid_replace(id, old_price, new_price, new_qty);
            else
                builder.on_ask_replace(id, old_price, new_price, new_qty);

            if (old_price == new_price && new_qty <= info.qty)
            {
                auto &dq = info.is_bid ? ref_bids[old_price] : ref_asks[old_price];
                auto it = std::find_if(dq.begin(), dq.end(), [&](const Level3Order &o) { return o.order_id == id; });
                it->qty = new_qty;
            }
            else if (info.is_bid)
            {
                erase_from_deque(ref_bids, old_price, id);
                ref_bids[new_price].push_back(Level3Order{id, new_qty});
            }
            else
            {
                erase_from_deque(ref_asks, old_price, id);
                ref_asks[new_price].push_back(Level3Order{id, new_qty});
            }
            info.price = new_price;
            info.qty = new_qty;
        }
        else
        {
            size_t pos = rng() % live_ids.size();
            uint64_t id = live_ids[pos];
            auto info = oracle_orders[id];

            if (info.is_bid)
            {
                builder.on_bid_cancel(id, info.price);
                erase_from_deque(ref_bids, info.price, id);
            }
            else
            {
                builder.on_ask_cancel(id, info.price);
                erase_from_deque(ref_asks, info.price, id);
            }
            oracle_orders.erase(id);
            live_ids[pos] = live_ids.back();
            live_ids.pop_back();
        }

        verify_state();
    }

    std::print("[PASS] {}\n", label);
}


template <
    std::unsigned_integral PriceT = uint64_t,
    PriceT TICK_SIZE = 1, 
    uint32_t MIN_LEVELS = 16,
    size_t MAX_LEVELS = 128,
    size_t MAX_ORDERS = 65536>
void test_matching_sweep_suite(const char *label)
{
    using Builder = Level3BookBuilder<
        PriceT,
        TICK_SIZE,
        uint64_t,
        uint32_t,
        void,
        UINT64_MAX,
        UINT64_MAX - 1,
        MIN_LEVELS,
        MAX_LEVELS,
        MAX_ORDERS>;


    struct FillRecord
    {
        PriceT price;
        uint64_t resting_id;
        uint32_t qty;
    };

    auto collect_orders = [](const Builder &b, const Level3Queue &q)
    {
        std::vector<Level3Order> out;
        b.for_each_order(q, [&](uint64_t id, uint32_t qty) 
        { 
            out.push_back(Level3Order{id, qty}); 
        });
        return out;
    };

    Builder b;
    std::vector<FillRecord> fills;
    auto record_fill = [&](PriceT price, uint64_t resting_id, uint32_t qty)
    {
        fills.push_back(FillRecord{price, resting_id, qty});
    };

    // 1. Non-crossing orders rest on their respective sides
    assert(b.submit_bid(1, PriceT{100}, 50u, record_fill) == 50);
    assert(b.submit_ask(2, PriceT{105}, 60u, record_fill) == 60);
    assert(fills.empty());
    assert(b.best_bid_price() == PriceT{100});
    assert(b.best_ask_price() == PriceT{105});

    // 2. Partial fill of best ask: resting order stays active & modifiable in order_map_
    fills.clear();
    assert(b.submit_bid(3, PriceT{105}, 25u, record_fill) == 0);
    assert(fills.size() == 1);
    assert(fills[0].price == PriceT{105} && fills[0].resting_id == 2 && fills[0].qty == 25);
    assert(b.best_ask_price() == PriceT{105});
    assert((collect_orders(b, b.best_ask_queue()) == std::vector<Level3Order>{{2, 35}}));

    // Verify order 2 is still tracked in order_map_ after partial fill
    b.on_modify(2, [](uint32_t &qty) { qty = 30; });
    assert((collect_orders(b, b.best_ask_queue()) == std::vector<Level3Order>{{2, 30}}));

    // 3. Multi-chunk FIFO sweep at single price level (CHUNK_CAP + 2 orders -> 2 chunks)
    constexpr uint64_t CAP = Builder::ChunkType::max_size();
    for (uint64_t id = 4; id <= CAP + 1; ++id)
    {
        b.on_ask_add(id, PriceT{105}, 10u);
    }
    b.on_ask_add(CAP + 2, PriceT{105}, 25u);
    b.on_ask_add(CAP + 3, PriceT{105}, 40u);

    fills.clear();
    // Fills order 2 (30) + orders [4 .. CAP + 1] ((CAP - 2) * 10) + 10 of order (CAP + 2)
    uint32_t sweep_qty = 30u + static_cast<uint32_t>(CAP - 2) * 10u + 10u;
    assert(b.submit_bid(999, PriceT{105}, sweep_qty, record_fill) == 0);
    assert(fills.size() == CAP);
    assert(fills[0].resting_id == 2 && fills[0].qty == 30);
    for (uint64_t i = 1; i <= CAP - 2; ++i)
    {
        assert(fills[i].resting_id == 3 + i && fills[i].qty == 10);
    }
    assert(fills[CAP - 1].resting_id == CAP + 2 && fills[CAP - 1].qty == 10);
    assert((collect_orders(b, b.best_ask_queue()) == std::vector<Level3Order>{{CAP + 2, 15}, {CAP + 3, 40}}));

    // Fully filled orders (2, 4) must be gone from order_map_
    b.on_modify(2, [](uint32_t &qty) { qty = 999; });
    b.on_ask_cancel(4, PriceT{105});
    assert((collect_orders(b, b.best_ask_queue()) == std::vector<Level3Order>{{CAP + 2, 15}, {CAP + 3, 40}}));

    // 4. Multi-level sweep across TopOfBook and SpillBook (TOP_CAPACITY = 16 -> add 20 levels)
    for (uint32_t i = 0; i < 20; ++i)
    {
        PriceT p = PriceT{106 + i};
        uint64_t id = 100 + i;
        b.on_ask_add(id, p, 10u);
    }

    fills.clear();
    // Consumes remaining 105 (10), 106 (10), 107 (10), 108 (10), 109 (10), 110 (10) = 60 total; 15 rests as bid @ 110
    uint32_t rem = b.submit_bid(200, PriceT{110}, 120u, record_fill);
    assert(rem == 15);
    assert(fills.size() == 7);
    assert(b.best_ask_price() == PriceT{111});
    assert(b.best_bid_price() == PriceT{110});
    assert((collect_orders(b, b.best_bid_queue()) == std::vector<Level3Order>{{200, 15}}));

    // 5. IOC sweep: fills crossed levels without resting unfilled remainder
    fills.clear();
    uint32_t ioc_rem = b.submit_bid_ioc(PriceT{112}, 35u, record_fill);
    assert(ioc_rem == 15);
    assert(fills.size() == 2);
    assert(b.best_ask_price() == PriceT{113});
    assert(b.best_bid_price() == PriceT{110});

    // 6. Ask sweep across bids (descending price order: 110 then 100)
    fills.clear();
    uint32_t ask_rem = b.submit_ask(300, PriceT{100}, 40u, record_fill);
    assert(ask_rem == 0);
    assert(fills.size() == 2);
    assert(fills[0].price == PriceT{110} && fills[0].resting_id == 200 && fills[0].qty == 15);
    assert(fills[1].price == PriceT{100} && fills[1].resting_id == 1 && fills[1].qty == 25);
    assert(b.best_bid_price() == PriceT{100});
    assert((collect_orders(b, b.best_bid_queue()) == std::vector<Level3Order>{{1, 25}}));

    // Ask IOC sweep exhausting remaining bid @ 100
    fills.clear();
    assert(b.submit_ask_ioc(PriceT{95}, 40u, record_fill) == 15);
    assert(fills.size() == 1);
    assert(b.bids_empty());

    // Clean up remaining asks (113 .. 125)
    for (uint32_t i = 7; i < 20; ++i)
    {
        b.on_ask_cancel(100 + i, PriceT{106 + i});
    }
    assert(b.empty());

    std::println("[PASS] test_matching_sweep_suite: {}", label);
}

struct TestOrderMeta
{
    uint32_t account = 0;
    uint32_t tag = 0;

    constexpr bool operator==(const TestOrderMeta &) const = default;
};

static_assert(ColumnElem<TestOrderMeta>);

void test_level3_order_meta_suite()
{
    using Builder = Level3BookBuilder<
        uint64_t,
        1ULL,
        uint64_t,
        uint32_t,
        TestOrderMeta, // (or void in test_prorata_sweep_suite)
        UINT64_MAX,
        UINT64_MAX - 1,
        16,
        128,
        65536>;

    struct OrderSnapshot
    {
        uint64_t id;
        uint32_t qty;
        TestOrderMeta meta;

        constexpr bool operator==(const OrderSnapshot &) const = default;
    };

    struct FillSnapshot
    {
        uint64_t price;
        uint64_t resting_id;
        uint32_t qty;
        TestOrderMeta meta;

        constexpr bool operator==(const FillSnapshot &) const = default;
    };

    auto collect_orders = [](const Builder &b, const Level3Queue &q)
    {
        std::vector<OrderSnapshot> out;
        b.for_each_order(q, [&](uint64_t id, uint32_t qty, const TestOrderMeta &meta) 
        { 
            out.push_back(OrderSnapshot{id, qty, meta}); 
        });
        return out;
    };

    Builder b;

    // 1. Add orders with metadata across multiple chunks
    b.on_ask_add(1, 105, 30u, TestOrderMeta{10, 1001});
    b.on_ask_add(2, 105, 40u, TestOrderMeta{20, 1002});
    b.on_ask_add(3, 106, 50u, TestOrderMeta{30, 1003});

    assert((collect_orders(b, b.best_ask_queue()) == std::vector<OrderSnapshot>{{1, 30, {10, 1001}},{2, 40, {20, 1002}}}));

    // 2. In-place modify mutating both qty and OrderMeta
    b.on_modify(2, [](uint32_t &qty, TestOrderMeta &meta)
    {
        qty      = 45;
        meta.tag = 2002; 
    });
    assert((collect_orders(b, b.best_ask_queue()) == std::vector<OrderSnapshot>{{1, 30, {10, 1001}}, {2, 45, {20, 2002}}}));

    // 3. Replace updating price, qty, and OrderMeta
    b.on_ask_replace(1, 105, 104, 25u, TestOrderMeta{11, 1011});
    assert(b.best_ask_price() == 104);
    assert((collect_orders(b, b.best_ask_queue()) == std::vector<OrderSnapshot>{{1, 25, {11, 1011}}}));

    // 4. Partial fill passes resting OrderMeta and keeps it intact in order_map_
    std::vector<FillSnapshot> fills;
    auto record_fill = [&](uint64_t price, uint64_t resting_id, uint32_t qty, const TestOrderMeta &meta)
    {
        fills.push_back(FillSnapshot{price, resting_id, qty, meta});
    };

    assert(b.submit_bid(100, 104, 10u, record_fill, TestOrderMeta{99, 9001}) == 0);
    assert((fills == std::vector<FillSnapshot>{ {104, 1, 10, {11, 1011}}, }));
    assert((collect_orders(b, b.best_ask_queue()) == std::vector<OrderSnapshot>{{1, 15, {11, 1011}}}));

    // 5. Full fill across multiple levels passes erased OrderMeta, and unfilled remainder rests with new OrderMeta
    fills.clear();
    uint32_t rem = b.submit_bid(101, 105, 80u, record_fill, TestOrderMeta{77, 7001});
    assert(rem == 20); // fills 15 @ 104 (id=1) + 45 @ 105 (id=2) = 60; 20 rests as bid @ 105
    assert((fills == std::vector<FillSnapshot>{{104, 1, 15, {11, 1011}}, {105, 2, 45, {20, 2002}}}));
    assert(b.best_bid_price() == 105);
    assert((collect_orders(b, b.best_bid_queue()) == std::vector<OrderSnapshot>{{101, 20, {77, 7001}}}));

    // 6. IOC sweep with metadata callback
    fills.clear();
    assert(b.submit_bid_ioc(106, 30u, record_fill) == 0);
    assert((fills == std::vector<FillSnapshot>{{106, 3, 30, {30, 1003}}}));

    // 7. Cancel remaining orders
    b.on_bid_cancel(101, 105);
    b.on_ask_cancel(3, 106);
    assert(b.empty());

    std::println("[PASS] test_level3_order_meta_suite");
}

void test_prorata_sweep_suite()
{
    struct FillEvent
    {
        uint64_t price;
        uint64_t id;
        uint32_t qty;
        bool operator==(const FillEvent &) const = default;
        auto operator<=>(const FillEvent &) const = default;
    };

    // 1. Proportional floor + largest-remaining dust rounding
    {
        Level3BookBuilder<uint64_t, 1, uint64_t, uint32_t, void, UINT64_MAX, UINT64_MAX - 1, 16, 128, 65536> b;

        b.on_ask_add(1, 100, 25);
        b.on_ask_add(2, 100, 30);
        b.on_ask_add(3, 100, 30);
        b.on_ask_add(4, 100, 15);

        std::vector<FillEvent> fills;
        uint32_t rem = b.submit_bid_prorata_ioc(100, 11, [&](uint64_t p, uint64_t id, uint32_t q)
        {
            fills.push_back(FillEvent{p, id, q});
        });

        assert(rem == 0);
        assert((std::multiset<FillEvent>(fills.begin(), fills.end()) == std::multiset<FillEvent>{
            {100, 1, 2}, {100, 2, 3}, {100, 3, 3}, {100, 4, 1}, // floor pass
            {100, 2, 1}, {100, 3, 1}                            // dust pass (top 2 by remaining size)
        }));

        std::vector<std::pair<uint64_t, uint32_t>> resting;
        b.for_each_order(b.best_ask_queue(), [&](uint64_t id, uint32_t q)
        {
            resting.emplace_back(id, q);
        });
        assert((resting == std::vector<std::pair<uint64_t, uint32_t>>{
            {1, 23}, {2, 26}, {3, 26}, {4, 14}
        }));
    }

    // 2. Multi-level sweep (full wipeout of level 100 + partial pro-rata on level 101)
    {
        Level3BookBuilder<uint64_t, 1, uint64_t, uint32_t, void, UINT64_MAX, UINT64_MAX - 1, 16, 128, 65536> b;
        b.on_ask_add(1, 100, 10);
        b.on_ask_add(2, 100, 20);
        b.on_ask_add(3, 101, 40);
        b.on_ask_add(4, 101, 60);

        std::vector<FillEvent> fills;
        uint32_t rem = b.submit_bid_prorata(99, 101, 55, [&](uint64_t p, uint64_t id, uint32_t q)
        {
            fills.push_back(FillEvent{p, id, q});
        });
        assert(rem == 0);
        assert(b.bids_empty());
        assert(b.best_ask_price() == 101);
        assert((fills == std::vector<FillEvent>{
            {100, 1, 10}, {100, 2, 20},
            {101, 3, 10}, {101, 4, 15}
        }));
    }

    // 3. Deep-level (> 256 orders) threshold binary search path + OrderMeta
    {
        struct Meta { uint32_t tag = 0; };
        Level3BookBuilder<uint64_t, 1, uint64_t, uint32_t, Meta, UINT64_MAX, UINT64_MAX - 1, 16, 128, 65536> b;

        for (uint32_t i = 0; i < 300; ++i)
            b.on_ask_add(i + 1, 500, (i < 100) ? 20u : 10u, Meta{i + 1});

        uint64_t total_filled = 0;
        uint32_t dust_fills   = 0;
        uint32_t rem = b.submit_bid_prorata_ioc(500, 450, [&](uint64_t, uint64_t id, uint32_t q, const Meta &m)
        {
            assert(m.tag == id);
            total_filled += q;
            if (q == 1 && id <= 50)
                ++dust_fills;
        });
        assert(rem == 0);
        assert(total_filled == 450);
        assert(dust_fills == 50);
    }

    std::println("[PASS] test_prorata_sweep_suite");
}


void test_builders()
{
    test_level2_book_builder<uint64_t, 1>("Level2BookBuilder<uint64_t, 16>");
    test_level2_book_builder<uint32_t, 1>("Level2BookBuilder<uint32_t, 16>");

    test_level3_book_builder<uint64_t, 1>("Level3BookBuilder<uint64_t, 16>");
    test_level3_book_builder<uint32_t, 1>("Level3BookBuilder<uint32_t, 16>");
    test_level3_order_meta_suite();

    test_matching_sweep_suite<uint64_t, 1>("uint64_t price, multi-chunk & spill sweep");
    test_prorata_sweep_suite();
}
