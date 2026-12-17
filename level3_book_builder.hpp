#pragma once

#include <algorithm>
#include <functional>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <bit>
#include <numeric>
#include "book.hpp"
#include "hash_map.hpp"
#include "order_chunk.hpp"
    
template <class... Ts>
struct Overloaded : Ts...
{
    using Ts::operator()...;
};

template <
    std::unsigned_integral PriceT,
    IndexableKey OrderIdT,
    std::unsigned_integral QtyT,
    typename OrderMeta = void,
    uint32_t MAX_ORDER_SLOTS = 65536,
    OrderIdT EMPTY_ORDER_ID = std::numeric_limits<OrderIdT>::max(),
    OrderIdT TOMBSTONE_ORDER_ID = std::numeric_limits<OrderIdT>::max() - 1,
    uint32_t TOP_CAPACITY = 32,
    uint32_t MAX_BUCKETS = 1024,
    uint32_t MAX_CHUNKS = 16384,
    uint32_t CHUNK_CAP = 64,
    uint32_t MAX_SPILL = std::min(column_batch_lanes<PriceT>(), column_batch_lanes<Level3Queue>()),
    uint32_t REFILL_THRESHOLD = (TOP_CAPACITY > MAX_SPILL + 2) ? (TOP_CAPACITY - MAX_SPILL - 2) : 0>
    requires((std::is_void_v<OrderMeta> || ColumnElem<OrderMeta>) &&
             CHUNK_CAP >= 1 && CHUNK_CAP <= 64 &&
             (MAX_ORDER_SLOTS & (MAX_ORDER_SLOTS - 1)) == 0 &&
             EMPTY_ORDER_ID != TOMBSTONE_ORDER_ID)
class Level3BookBuilder
{
public:
    using MapValue = std::conditional_t<
        std::is_void_v<OrderMeta>,
        std::tuple<uint32_t>,
        std::tuple<uint32_t, OrderMeta>>;
    using OrderMap = SimdBucketHashMap<OrderIdT, MapValue, MAX_ORDER_SLOTS, EMPTY_ORDER_ID, TOMBSTONE_ORDER_ID>;
    using LevelPool = BucketPool<PriceT, Level3Queue, MAX_BUCKETS>;
    using AskBook = Book<PriceT, 1, Level3Queue, TOP_CAPACITY, MAX_BUCKETS, std::less<>, MAX_SPILL, REFILL_THRESHOLD>;
    using BidBook = Book<PriceT, 1, Level3Queue, TOP_CAPACITY, MAX_BUCKETS, std::greater<>, MAX_SPILL, REFILL_THRESHOLD>;
    using Orders = ChunkPool<MAX_CHUNKS, CHUNK_CAP, OrderIdT, QtyT>;

private:
    LevelPool level_pool;
    AskBook asks{level_pool};
    BidBook bids{level_pool};
    Orders chunks;
    OrderMap orders;

    static constexpr uint32_t pack_handle(uint32_t chunk_idx, uint32_t slot)
    {
        return chunk_idx * CHUNK_CAP + slot;
    }

    static constexpr std::pair<uint32_t, uint32_t> unpack_handle(uint32_t handle) noexcept
    {
        return {handle / CHUNK_CAP, handle % CHUNK_CAP};
    }

    template <typename BookT>
    uint32_t append_order(BookT &book, PriceT price, OrderIdT order_id, QtyT qty)
    {
        uint32_t chunk_idx = 0;
        uint32_t slot = 0;

        book.insert_or_update(price, [&](Level3Queue &q)
        {
            chunk_idx = (q.tail != Level3Queue::INVALID_IDX && chunks[q.tail].can_append())
                            ? q.tail
                            : q.push_back(chunks, chunks.allocate());
            slot = chunks[chunk_idx].append(order_id, qty); 
        });

        return pack_handle(chunk_idx, slot);
    }

    template <typename BookT>
    void remove_order(BookT &book, PriceT price, uint32_t handle)
    {
        auto [chunk_idx, slot] = unpack_handle(handle);
        auto &chunk = chunks[chunk_idx];
        chunk.erase(slot);
        if (!chunk.is_empty())
            return;

        bool level_empty = false;
        book.update(price, [&](Level3Queue &q) { level_empty = q.unlink(chunks, chunk); });
        chunks.deallocate(chunk_idx);
        if (level_empty)
            book.remove(price);
    }

public:
    Level3BookBuilder() = default;
    Level3BookBuilder(const Level3BookBuilder &) = delete;
    Level3BookBuilder &operator=(const Level3BookBuilder &) = delete;

    void on_bid_add(OrderIdT order_id, PriceT price, QtyT qty, auto &&...meta)
    {
        uint32_t handle = append_order(bids, price, order_id, qty);
        orders.insert(order_id, handle, std::forward<decltype(meta)>(meta)...);
    }

    void on_ask_add(OrderIdT order_id, PriceT price, QtyT qty, auto &&...meta)
    {
        uint32_t handle = append_order(asks, price, order_id, qty);
        orders.insert(order_id, handle, std::forward<decltype(meta)>(meta)...);
    }

    void on_modify(OrderIdT order_id, auto &&fn)
    {
        orders.modify(order_id, [&](MapValue &val)
        {
            auto [c, slot] = unpack_handle(std::get<0>(val));
            auto &chunk = chunks[c];
            QtyT qty = chunk.template get<1>(slot);
            std::apply([&](uint32_t &, auto &...meta) 
            {
                std::forward<decltype(fn)>(fn)(qty, meta...);
            }, val);
            chunk.template set<1>(slot, qty);
        });
    }

    void on_bid_replace(OrderIdT order_id, PriceT old_price, PriceT new_price, QtyT new_qty, auto &&...new_meta)
    {
        if(auto found = orders.erase(order_id)) [[likely]]
        {
            remove_order(bids, old_price, std::get<0>(*found));
            uint32_t next_handle = append_order(bids, new_price, order_id, new_qty);
            orders.insert(order_id, next_handle, std::forward<decltype(new_meta)>(new_meta)...);
        }
    }

    void on_ask_replace(OrderIdT order_id, PriceT old_price, PriceT new_price, QtyT new_qty, auto &&...new_meta)
    {
        if(auto found = orders.erase(order_id)) [[likely]]
        {
            remove_order(asks, old_price, std::get<0>(*found));
            uint32_t next_handle = append_order(asks, new_price, order_id, new_qty);
            orders.insert(order_id, next_handle, std::forward<decltype(new_meta)>(new_meta)...);
        }
    }

    void on_bid_cancel(OrderIdT order_id, PriceT price)
    {
        if (auto found = orders.erase(order_id)) [[likely]]
        {
            remove_order(bids, price, std::get<0>(*found));
        }
    }

    void on_ask_cancel(OrderIdT order_id, PriceT price)
    {
        if (auto found = orders.erase(order_id)) [[likely]]
        {
            remove_order(asks, price, std::get<0>(*found));
        }
    }

    void for_each_order(const Level3Queue &q, auto &&fn) const
    {
        constexpr bool pass_meta = []() consteval 
        {
            if constexpr (std::tuple_size_v<MapValue> > 1)
                return std::invocable<decltype(fn), const OrderIdT &, const QtyT &, const OrderMeta &>;
            else
                return false;
        }();

        q.for_each(chunks, [&](uint32_t, uint32_t, OrderIdT id_val, QtyT q_val)
        {
            if constexpr (pass_meta)
            {
                auto found = orders.find(id_val);
                std::forward<decltype(fn)>(fn)(id_val, q_val, std::get<1>(*found));
            }
            else
            {
                std::forward<decltype(fn)>(fn)(id_val, q_val);
            }
        });
    }

    auto sweep_book(auto &book, PriceT limit_price, QtyT qty, auto &&on_fill)
    {
        [[assume(qty>0)]];
        constexpr bool pass_meta = []() consteval 
        {
            if constexpr (std::tuple_size_v<MapValue> > 1)
                return std::invocable<decltype(on_fill), PriceT, OrderIdT, QtyT, const OrderMeta &>;
            else
                return false;
        }();

        book.sweep(limit_price, [&](PriceT best_p, Level3Queue &q) -> std::pair<bool, bool>
        {
            qty = q.template consume<1>(chunks, qty, [&]<bool FullyFilled>(OrderIdT resting_id, QtyT fill_qty)
            {
                if constexpr (pass_meta)
                {
                    auto found = [&] {
                        if constexpr (FullyFilled) return orders.erase(resting_id);
                        else                       return orders.find(resting_id);
                    }();
                    std::forward<decltype(on_fill)>(on_fill)(best_p, resting_id, fill_qty, std::get<1>(*found));
                }
                else
                {
                    if constexpr (FullyFilled)
                        orders.erase(resting_id);
                    std::forward<decltype(on_fill)>(on_fill)(best_p, resting_id, fill_qty);
                }
            });
            return {q.empty(), qty > 0};
        });
        return qty;
    }


    QtyT sweep_prorata(auto &book, PriceT limit_price, QtyT qty, auto &&on_fill)
    {
        [[assume(qty>0)]];

        constexpr bool pass_meta = []() consteval
        {
            if constexpr (std::tuple_size_v<MapValue> > 1)
                return std::invocable<decltype(on_fill), PriceT, OrderIdT, QtyT, const OrderMeta &>;
            else
                return false;
        }();

        auto emit_fill = [&]<bool FullyFilled>(PriceT best_p, OrderIdT resting_id, QtyT fill_qty)
        {
            if constexpr (pass_meta)
            {
                auto found = [&]
                {
                    if constexpr (FullyFilled)
                        return orders.erase(resting_id);
                    else
                        return orders.find(resting_id);
                }();
                std::forward<decltype(on_fill)>(on_fill)(best_p, resting_id, fill_qty, std::get<1>(*found));
            }
            else
            {
                if constexpr (FullyFilled)
                    orders.erase(resting_id);
                std::forward<decltype(on_fill)>(on_fill)(best_p, resting_id, fill_qty);
            }
        };

        book.sweep(limit_price, [&](PriceT best_p, Level3Queue &q) -> std::pair<bool, bool>
        {
            uint64_t total_qty = 0;
            uint32_t order_cnt = 0;
            q.for_each_chunk(chunks, [&](uint32_t, const auto &chunk)
            {
                const auto &arr = chunk.orders;
                order_cnt += static_cast<uint32_t>(std::popcount(arr.active_mask));
                arr.template for_each_elem<1>(Overloaded
                {
                    [&](auto reg_mask, __m512i v) { total_qty += RegTraits<QtyT>::reduce_add(reg_mask, v); },
                    [&](const QtyT &q_val)        { total_qty += q_val; }
                });
            });

            if (uint64_t{qty} >= total_qty)
            {
                qty = q.template consume<1>(chunks, qty, [&]<bool FullyFilled>(OrderIdT resting_id, QtyT fill_qty)
                {
                    emit_fill.template operator()<FullyFilled>(best_p, resting_id, fill_qty);
                });
                return {q.empty(), qty > 0};
            }
            
            uint64_t matched = 0;
            auto run_floor_pass = [&](auto &&on_rem)
            {
                q.for_each_chunk(chunks, [&](uint32_t c, auto &chunk)
                {
                    chunk.for_each([&](uint32_t slot, OrderIdT resting_id, QtyT resting_qty)
                    {
                        using WideT  = std::conditional_t<sizeof(QtyT) <= 4, uint64_t, __uint128_t>;
                        QtyT floor_qty = static_cast<QtyT>((WideT{resting_qty} * WideT{qty}) / total_qty);
                        QtyT rem_qty = resting_qty - floor_qty;
                        
                        on_rem(c, slot, rem_qty);
                        if (floor_qty > 0)
                        {
                            chunk.template set<1>(slot, rem_qty);
                            emit_fill.template operator()<false>(best_p, resting_id, floor_qty);
                            matched += floor_qty;
                        }
                    });
                });
            };

            auto apply_dust = [&](auto &chunk, uint32_t slot, OrderIdT resting_id, QtyT cur_qty)
            {
                if (cur_qty == 1)
                {
                    chunk.erase(slot);
                    emit_fill.template operator()<true>(best_p, resting_id, QtyT{1});
                    if (chunk.is_empty()) [[unlikely]]
                        q.unlink(chunks, chunk);
                }
                else
                {
                    chunk.template set<1>(slot, cur_qty - QtyT{1});
                    emit_fill.template operator()<false>(best_p, resting_id, QtyT{1});
                }
            };

            constexpr uint32_t STACK_CAP = 256;
            if (order_cnt <= STACK_CAP)
            {
                 constexpr uint32_t SEQ_BITS  = std::bit_width(STACK_CAP - 1);

                struct PackedDustEntry
                {
                    uint32_t packed;
                    QtyT qty;

                    static constexpr PackedDustEntry make(uint32_t h, uint32_t s, QtyT qty) noexcept { return {(h << SEQ_BITS) | s, qty}; }
                    constexpr uint32_t handle() const noexcept { return packed >> SEQ_BITS; }
                    constexpr uint32_t seq() const noexcept { return packed & ((1u << SEQ_BITS) - 1u); }

                };

                struct WideDustEntry
                {
                    uint32_t h;
                    uint32_t s;
                    QtyT qty;

                    static constexpr WideDustEntry make(uint32_t h, uint32_t s, QtyT qty) noexcept { return {h, s, qty}; }
                    constexpr uint32_t handle() const noexcept { return h; }
                    constexpr uint32_t seq() const noexcept { return s; }

                };

                using Entry = std::conditional_t<(SEQ_BITS + std::bit_width(CHUNK_CAP - 1) + std::bit_width(MAX_CHUNKS - 1) <= 32), PackedDustEntry, WideDustEntry>;

                [[indeterminate]] Entry buf[STACK_CAP];
                uint32_t n = 0;

                run_floor_pass([&](uint32_t c, uint32_t slot, QtyT rem_qty)
                {
                    buf[n] = Entry::make(pack_handle(c, slot), n, rem_qty);
                    ++n;
                });

                uint32_t dust = static_cast<uint32_t>(uint64_t{qty} - matched);
                [[assume(dust < n)]];
                if (dust > 0)
                {
                    std::nth_element(buf, buf + dust, buf + n,[](const auto &a, const auto &b) 
                    { 
                        return std::pair(b.qty, a.seq()) < std::pair(a.qty, b.seq());
                    });
                    for (uint32_t i = 0; i < dust; ++i)
                    {
                        auto [c, slot] = unpack_handle(buf[i].handle());
                        auto &chunk = chunks[c];
                        apply_dust(chunk, slot, chunk.template get<0>(slot), buf[i].qty);
                    }
                }
            }
            else
            {
                QtyT max_rem = 0;
                run_floor_pass([&](uint32_t, uint32_t, QtyT rem_qty)
                {
                    max_rem = std::max(max_rem, rem_qty);
                });

                if (uint64_t dust = uint64_t{qty} - matched; dust > 0)
                {
                    QtyT lo = 1, hi = max_rem, thresh = max_rem;
                    uint64_t gt_cnt = 0;

                    while (lo <= hi)
                    {
                        QtyT mid = std::midpoint(lo, hi);
                        uint64_t c_gt = 0, c_ge = 0;

                        q.for_each_chunk(chunks, [&](uint32_t, const auto &chunk)
                        {
                            chunk.orders.template for_each_elem<1>(Overloaded
                            {
                                [&](auto reg_mask, __m512i v)
                                {
                                    using Tr = RegTraits<QtyT>;
                                    c_gt += std::popcount(Tr::cmpgt(reg_mask, v, Tr::set(mid)));
                                    c_ge += std::popcount(Tr::cmpge(reg_mask, v, Tr::set(mid)));
                                },
                                [&](const QtyT &rem_qty)
                                {
                                    c_gt += (rem_qty > mid);
                                    c_ge += (rem_qty >= mid);
                                }
                            });
                        });

                        if (c_gt <= dust && dust < c_ge)
                        {
                            thresh = mid;
                            gt_cnt = c_gt;
                            break;
                        }
                        (c_gt > dust) ? (lo = mid + 1) : (hi = mid - 1);
                    }

                    uint64_t tie_quota = dust - gt_cnt;
                    q.for_each_chunk(chunks, [&](uint32_t, auto &chunk)
                    {
                        chunk.for_each([&](uint32_t slot, OrderIdT resting_id, QtyT resting_qty)
                        {
                            if (resting_qty > thresh)
                            {
                                apply_dust(chunk, slot, resting_id, resting_qty);
                            }
                            else if (resting_qty == thresh && tie_quota > 0)
                            {
                                --tie_quota;
                                apply_dust(chunk, slot, resting_id, resting_qty);
                            }
                        });
                    });
                }
            }

            qty = 0;
            return {false, false};
        });

        return qty;
    }
    
    auto submit_bid(OrderIdT order_id, PriceT limit_price, QtyT qty, auto &&on_fill, auto &&...meta)
    {
        auto rem = sweep_book(asks, limit_price, qty, std::forward<decltype(on_fill)>(on_fill));
        if (rem > 0)
            on_bid_add(order_id, limit_price, rem, std::forward<decltype(meta)>(meta)...);
        return rem;
    }

    auto submit_ask(OrderIdT order_id, PriceT limit_price, QtyT qty, auto &&on_fill, auto &&...meta)
    {
        auto rem = sweep_book(bids, limit_price, qty, std::forward<decltype(on_fill)>(on_fill));
        if (rem > 0)
            on_ask_add(order_id, limit_price, rem, std::forward<decltype(meta)>(meta)...);
        return rem;
    }

    auto submit_bid_ioc(PriceT limit_price, QtyT qty, auto &&on_fill)
    {
        return sweep_book(asks, limit_price, qty, std::forward<decltype(on_fill)>(on_fill));
    }

    auto submit_ask_ioc(PriceT limit_price, QtyT qty, auto &&on_fill)
    {
        return sweep_book(bids, limit_price, qty, std::forward<decltype(on_fill)>(on_fill));
    }

    auto submit_bid_prorata_ioc(PriceT limit_price, QtyT qty, auto &&on_fill)
    {
        return sweep_prorata(asks, limit_price, qty, std::forward<decltype(on_fill)>(on_fill));
    }

    auto submit_ask_prorata_ioc(PriceT limit_price, QtyT qty, auto &&on_fill)
    {
        return sweep_prorata(bids, limit_price, qty, std::forward<decltype(on_fill)>(on_fill));
    }

    auto submit_bid_prorata(OrderIdT order_id, PriceT limit_price, QtyT qty, auto &&on_fill, auto &&...meta)
    {
        auto rem = sweep_prorata(asks, limit_price, qty, std::forward<decltype(on_fill)>(on_fill));
        if (rem > 0)
            on_bid_add(order_id, limit_price, rem, std::forward<decltype(meta)>(meta)...);
        return rem;
    }

    auto submit_ask_prorata(OrderIdT order_id, PriceT limit_price, QtyT qty, auto &&on_fill, auto &&...meta)
    {
        auto rem = sweep_prorata(bids, limit_price, qty, std::forward<decltype(on_fill)>(on_fill));
        if (rem > 0)
            on_ask_add(order_id, limit_price, rem, std::forward<decltype(meta)>(meta)...);
        return rem;
    }

    bool empty() const { return asks.empty() && bids.empty(); }
    bool asks_empty() const { return asks.empty(); }
    bool bids_empty() const { return bids.empty(); }
    PriceT best_ask_price() const { return asks.best_price(); }
    PriceT best_bid_price() const { return bids.best_price(); }

    Level3Queue best_ask_queue() const { return asks.best_data(); }
    Level3Queue best_bid_queue() const { return bids.best_data(); }
};

