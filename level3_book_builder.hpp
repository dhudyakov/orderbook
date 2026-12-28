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
    
template <
    std::unsigned_integral PriceT,
    PriceT TICK_SIZE,
    IndexableKey OrderIdT,
    std::unsigned_integral QtyT,
    typename OrderMeta,
    OrderIdT EMPTY_ORDER_ID,
    size_t MIN_LEVELS,
    size_t MAX_LEVELS,
    size_t MAX_ORDERS>
    requires (FastSimdElem<PriceT> &&
              (std::is_void_v<OrderMeta> || ColumnElem<OrderMeta>) &&
              MIN_LEVELS >= 1 &&
              MAX_LEVELS >= MIN_LEVELS &&
              MAX_ORDERS >= 1)
class Level3BookBuilder
{
public:
    using MapValue = std::conditional_t<
        std::is_void_v<OrderMeta>,
        PackedStruct<uint32_t>,
        PackedStruct<uint32_t, OrderMeta>>;


    static constexpr size_t MAX_CHUNKS = align_up(MAX_ORDERS, 64uz) / 64uz + MAX_LEVELS;

    using LevelPool = BucketPool<MAX_LEVELS, PriceT, Level3Queue>;
    using AskBook   = Book<LevelPool, TICK_SIZE, MIN_LEVELS, std::less<>>;
    using BidBook   = Book<LevelPool, TICK_SIZE, MIN_LEVELS, std::greater<>>;
    using Orders    = ChunkPool<MAX_CHUNKS, 64, OrderIdT, QtyT>;
    using ChunkType = typename Orders::value_type;
    using OrderMap  = SimdBucketHashMap<OrderIdT, MapValue, Orders::max_size() * ChunkType::max_size() * 2, EMPTY_ORDER_ID>;


private:
    LevelPool level_pool;
    AskBook asks{level_pool};
    BidBook bids{level_pool};
    Orders chunks;
    OrderMap orders;

    static constexpr uint32_t pack_handle(uint32_t chunk_idx, uint32_t slot)
    {
        return chunk_idx * ChunkType::max_size() + slot;
    }

    static constexpr std::pair<uint32_t, uint32_t> unpack_handle(uint32_t handle) noexcept
    {
        return {handle / ChunkType::max_size(), handle % ChunkType::max_size()};
    }

    template <typename BookT>
    void add_order(BookT &book, OrderIdT order_id, PriceT price, QtyT qty, auto &&...meta)
    {
        orders.insert(order_id, [=, this, &book, &meta...]() -> std::optional<MapValue>
        {
            auto handle = append_order(book, price, order_id, qty);
            if (!handle) [[unlikely]]
                return std::nullopt;
            return MapValue{*handle, std::forward<decltype(meta)>(meta)...};
        });
    }

    template <typename BookT>
    void cancel_order(BookT &book, OrderIdT order_id, PriceT price)
    {
        orders.erase(order_id, [=, this, &book](const MapValue &val)
        {
            remove_order(book, price, get<0>(val));
        });
    }

    template <typename BookT>
    std::optional<uint32_t> append_order(BookT &book, PriceT price, OrderIdT order_id, QtyT qty)
    {
        std::optional<uint32_t> result;

        book.insert_or_update(price, [=, this, &result](Level3Queue &q)
        {
            uint32_t chunk_idx = (q.tail != Level3Queue::INVALID_IDX && chunks[q.tail].can_append())
                                     ? q.tail
                                     : q.push_back(chunks, chunks.allocate());
            uint32_t slot = chunks[chunk_idx].append(order_id, qty);
            result = pack_handle(chunk_idx, slot);
        });

        return result;
    }

    template <typename BookT>
    void remove_order(BookT &book, PriceT price, uint32_t handle)
    {
        auto [chunk_idx, slot] = unpack_handle(handle);
        auto &chunk = chunks[chunk_idx];
        chunk.erase(slot);

        if (chunk.is_empty()) [[unlikely]]
        {
            bool level_empty = false;
            book.update(price, [&](Level3Queue &q) { level_empty = q.unlink(chunks, chunk); });
            chunks.deallocate(chunk_idx);
            if (level_empty)
                book.remove(price);
            return;
        }

        if (!chunk.is_dense() && !book.is_top(price)) [[unlikely]]
            try_compact(chunk_idx);
    }

    template <typename BookT>
    void replace_order(BookT &book, OrderIdT order_id, PriceT old_price, PriceT new_price, QtyT new_qty, auto &&...new_meta)
    {
        orders.erase(order_id, [=, this, &book, &new_meta...](MapValue &val) -> bool
        {
            uint32_t handle = get<0>(val);
            if (old_price == new_price)
            {
                auto [c, slot] = unpack_handle(handle);
                auto &chunk = chunks[c];
                if (new_qty <= chunk.template get<1>(slot))
                {
                    chunk.template set<1>(slot, new_qty);
                    val = MapValue{handle, std::forward<decltype(new_meta)>(new_meta)...};
                    return false; // keep in map
                }
            }

            remove_order(book, old_price, handle);
            if (auto next_handle = append_order(book, new_price, order_id, new_qty)) [[likely]]
            {
                val = MapValue{*next_handle, std::forward<decltype(new_meta)>(new_meta)...};
                return false; // keep in map
            }
            return true; // erase from map in place (no re-hash)
        });
    }



public:
    Level3BookBuilder() = default;
    Level3BookBuilder(const Level3BookBuilder &) = delete;
    Level3BookBuilder &operator=(const Level3BookBuilder &) = delete;

    void on_bid_add(OrderIdT order_id, PriceT price, QtyT qty, auto &&...meta)
    {
        add_order(bids, order_id, price, qty, std::forward<decltype(meta)>(meta)...);
    }

    void on_ask_add(OrderIdT order_id, PriceT price, QtyT qty, auto &&...meta)
    {
        add_order(asks, order_id, price, qty, std::forward<decltype(meta)>(meta)...);
    }

    void on_modify(OrderIdT order_id, auto &&fn)
    {
        orders.modify(order_id, [&](MapValue &val)
        {
            auto [c, slot] = unpack_handle(get<0>(val));
            auto &chunk = chunks[c];
            QtyT qty = chunk.template get<1>(slot);
            [&]<size_t... Is>(std::index_sequence<Is...>)
            {
                std::forward<decltype(fn)>(fn)(qty, get<Is + 1>(val)...);
            }(std::make_index_sequence<MapValue::size() - 1>{});
            chunk.template set<1>(slot, qty);
        });
    }

    void on_bid_replace(OrderIdT order_id, PriceT old_price, PriceT new_price, QtyT new_qty, auto &&...new_meta)
    {
        replace_order(bids, order_id, old_price, new_price, new_qty, std::forward<decltype(new_meta)>(new_meta)...);
    }

    void on_ask_replace(OrderIdT order_id, PriceT old_price, PriceT new_price, QtyT new_qty, auto &&...new_meta)
    {
        replace_order(asks, order_id, old_price, new_price, new_qty, std::forward<decltype(new_meta)>(new_meta)...);
    }

    void on_bid_cancel(OrderIdT order_id, PriceT price)
    {
        cancel_order(bids, order_id, price);
    }

    void on_ask_cancel(OrderIdT order_id, PriceT price)
    {
        cancel_order(asks, order_id, price);
    }

    void for_each_order(const Level3Queue &q, auto &&fn) const
    {
        constexpr bool pass_meta = []() consteval 
        {
            if constexpr (MapValue::size() > 1)
                return std::invocable<decltype(fn), const OrderIdT &, const QtyT &, const OrderMeta &>;
            else
                return false;
        }();

        q.for_each(chunks, [&](uint32_t, uint32_t, OrderIdT id_val, QtyT q_val)
        {
            if constexpr (pass_meta)
            {
                orders.find(id_val, [=, &fn](const MapValue &val)
                {
                    std::forward<decltype(fn)>(fn)(id_val, q_val, get<1>(val));
                });
            }
            else
            {
                std::forward<decltype(fn)>(fn)(id_val, q_val);
            }
        });
    }

    auto sweep_book(auto &book, PriceT limit_price, QtyT qty, auto &&on_fill)
    {
        [[assume(qty > 0)]];
        constexpr bool pass_meta = []() consteval 
        {
            if constexpr (MapValue::size() > 1)
                return std::invocable<decltype(on_fill), PriceT, OrderIdT, QtyT, const OrderMeta &>;
            else
                return false;
        }();

        book.sweep(limit_price, [&](PriceT best_p, Level3Queue &q) -> std::pair<bool, bool>
        {
            qty = q.template consume<1>(chunks, qty, [=, this, &on_fill]<bool FullyFilled>(OrderIdT resting_id, QtyT fill_qty)
            {
                if constexpr (pass_meta)
                {
                    if constexpr (FullyFilled)
                    {
                        orders.erase(resting_id, [=, this, &on_fill](const MapValue &val)
                        {
                            std::forward<decltype(on_fill)>(on_fill)(best_p, resting_id, fill_qty, get<1>(val));
                        });
                    }
                    else
                    {
                        orders.find(resting_id, [=, this, &on_fill](const MapValue &val)
                        {
                            std::forward<decltype(on_fill)>(on_fill)(best_p, resting_id, fill_qty, get<1>(val));
                        });
                    }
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
            if constexpr (MapValue::size() > 1)
                return std::invocable<decltype(on_fill), PriceT, OrderIdT, QtyT, const OrderMeta &>;
            else
                return false;
        }();

        auto emit_fill = [this, &on_fill]<bool FullyFilled>(PriceT best_p, OrderIdT resting_id, QtyT fill_qty)
        {
            if constexpr (pass_meta)
            {
                if constexpr (FullyFilled)
                {
                    orders.erase(resting_id, [best_p, resting_id, fill_qty, &on_fill](const MapValue &val)
                    {
                        std::forward<decltype(on_fill)>(on_fill)(best_p, resting_id, fill_qty, get<1>(val));
                    });
                }
                else
                {
                    orders.find(resting_id, [best_p, resting_id, fill_qty, &on_fill](const MapValue &val)
                    {
                        std::forward<decltype(on_fill)>(on_fill)(best_p, resting_id, fill_qty, get<1>(val));
                    });
                }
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

            auto apply_dust = [&](uint32_t c, auto &chunk, uint32_t slot, OrderIdT resting_id, QtyT cur_qty)
            {
                if (cur_qty == 1)
                {
                    chunk.erase(slot);
                    emit_fill.template operator()<true>(best_p, resting_id, QtyT{1});
                    if (chunk.is_empty()) [[unlikely]]
                    {
                        q.unlink(chunks, chunk);
                        chunks.deallocate(c);
                    }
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

                using Entry = std::conditional_t<
                    (SEQ_BITS + std::bit_width(ChunkType::max_size() - 1u) + std::bit_width(Orders::max_size() - 1uz) <= 32uz),
                    PackedDustEntry,
                    WideDustEntry>;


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
                        apply_dust(c, chunk, slot, chunk.template get<0>(slot), buf[i].qty);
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
                        using Tr = RegTraits<QtyT>;
                        __m512i vmid = Tr::set(mid);

                        q.for_each_chunk(chunks, [&](uint32_t, const auto &chunk)
                        {
                            chunk.orders.template for_each_elem<1>(Overloaded
                            {
                                [&](auto reg_mask, __m512i v)
                                {
                                    c_gt += std::popcount(Tr::cmpgt(reg_mask, v, vmid));
                                    c_ge += std::popcount(Tr::cmpge(reg_mask, v, vmid));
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
                    q.for_each_chunk(chunks, [this, best_p, thresh, &tie_quota, &apply_dust](uint32_t c, auto &chunk)
                    {
                        chunk.for_each([this, c, &chunk, best_p, thresh, &tie_quota, &apply_dust](uint32_t slot, OrderIdT resting_id, QtyT resting_qty)
                        {
                            if (resting_qty > thresh)
                            {
                                apply_dust(c, chunk, slot, resting_id, resting_qty);
                            }
                            else if (resting_qty == thresh && tie_quota > 0)
                            {
                                --tie_quota;
                                apply_dust(c, chunk, slot, resting_id, resting_qty);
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

    void try_compact(uint32_t chunk_idx)
    {
        auto &chunk = chunks[chunk_idx];
        auto update_handle = [this](uint32_t target_chunk)
        {
            return [=, this](OrderIdT id, uint32_t new_slot)
            {
                orders.modify(id, [=](MapValue &val)
                {
                    get<0>(val) = pack_handle(target_chunk, new_slot);
                });
            };
        };

        uint32_t prev_idx = chunk.prev;
        uint32_t next_idx = chunk.next;

        if (prev_idx != ChunkType::INVALID_IDX &&
            next_idx != ChunkType::INVALID_IDX &&
            chunks[prev_idx].orders.count() <= ChunkType::COMPACT_LANES)
        {
            auto &prev_chunk = chunks[prev_idx];
            prev_chunk.template merge_from<0>(chunk, update_handle(prev_idx));
            prev_chunk.next = next_idx;
            chunks[next_idx].prev = prev_idx;
            chunks.deallocate(chunk_idx);
            return;
        }

        chunk.template compact<0>(update_handle(chunk_idx));

        if (next_idx != ChunkType::INVALID_IDX &&
            chunks[next_idx].next != ChunkType::INVALID_IDX &&
            chunks[next_idx].orders.count() <= ChunkType::COMPACT_LANES)
        {
            auto &next_chunk = chunks[next_idx];
            chunk.template merge_from<0>(next_chunk, update_handle(chunk_idx));
            chunk.next = next_chunk.next;
            chunks[next_chunk.next].prev = chunk_idx;
            chunks.deallocate(next_idx);
        }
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

