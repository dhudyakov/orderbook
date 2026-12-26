#pragma once

#include <bit>
#include <tuple>
#include <utility>
#include <type_traits>
#include "masked_array.hpp"
#include "object_pool.hpp"

template <size_t I>
decltype(auto) select(auto &&...args)
{
    return std::get<I>(std::forward_as_tuple(std::forward<decltype(args)>(args)...));
}


template <uint32_t CHUNK_CAP, ColumnElem... ColTs>
    requires (CHUNK_CAP >= 1 && CHUNK_CAP <= 64)
struct OrderChunk
{
    static constexpr uint32_t INVALID_IDX = UINT32_MAX;

    rebind_offset_t<OffsetMaskedArray<CHUNK_CAP, 0, ColTs...>, uint32_t, uint32_t, MaskedArrayStorage<CHUNK_CAP, ColTs...>> orders{};
    uint32_t prev = INVALID_IDX;
    uint32_t next = INVALID_IDX;
    MaskedArrayStorage<CHUNK_CAP, ColTs...> orders_storage;

    OrderChunk() noexcept
    {
        static_assert(has_valid_storage_offset(^^OrderChunk::orders, ^^OrderChunk::orders_storage));
    }

    static constexpr uint32_t max_size() noexcept { return CHUNK_CAP; }

    bool is_empty() const
    {
        return orders.is_empty();
    }

    bool can_append() const
    {
        if constexpr (CHUNK_CAP < 64)
            [[assume((orders.active_mask >> CHUNK_CAP) == 0)]];
        return orders.active_mask < (1ULL << (CHUNK_CAP - 1));
    }

    uint32_t append(auto &&...cols)
        requires(sizeof...(cols) == sizeof...(ColTs))
    {
        [[assume(can_append())]];
        uint32_t slot = 64u - std::countl_zero(orders.active_mask);
        [[assume(slot < CHUNK_CAP && !orders.contains(slot))]];
        orders.set(slot, std::forward<decltype(cols)>(cols)...);
        return slot;
    }

    void erase(uint32_t slot)
    {
        [[assume(slot < CHUNK_CAP && orders.contains(slot))]];
        orders.erase(slot);
    }

    uint32_t front_slot() const
    {
        [[assume(!is_empty())]];
        uint32_t slot = std::countr_zero(orders.active_mask);
        [[assume(slot < CHUNK_CAP && orders.contains(slot))]];
        return slot;
    }

    template <size_t Col = 0>
    decltype(auto) get(this auto &&self, uint32_t slot)
    {
        [[assume(slot < CHUNK_CAP && self.orders.contains(slot))]];
        return self.orders.template get<Col>(slot);
    }

    template <size_t Col = 0>
    void set(uint32_t slot, auto &&val)
    {
        [[assume(slot < CHUNK_CAP && orders.contains(slot))]];
        orders.template column<Col>().set(slot, std::forward<decltype(val)>(val));
    }

    template <size_t Col = 0>
    decltype(auto) front(this auto &&self)
    {
        [[assume(!self.is_empty())]];
        return self.template get<Col>(self.front_slot());
    }

    void for_each(this auto &&self, auto &&fn)
    {
        self.orders.for_each(std::forward<decltype(fn)>(fn));
    }

    template <size_t QtyCol = 0>
        requires(QtyCol < sizeof...(ColTs))
    auto consume(std::unsigned_integral auto rem, auto &&on_order)
    {
        if (rem == 0)
            return rem;

        using QtyT = decltype(rem);
        orders.for_each([&](uint32_t slot, auto &&...cols) -> bool
        {
            [[assume(rem > 0)]];
            return [&]<size_t... Is>(std::index_sequence<Is...>) -> bool
            {
                if (QtyT resting_qty = select<QtyCol>(cols...); resting_qty <= rem)
                {
                    QtyT fill_qty = resting_qty;
                    std::forward<decltype(on_order)>(on_order).template operator()<true>(
                        select<Is == QtyCol>(select<Is>(cols...), fill_qty)...
                    );
                    rem -= fill_qty;
                    erase(slot);
                    return rem > 0;
                }
                else
                {
                    std::forward<decltype(on_order)>(on_order).template operator()<false>(
                        select<Is == QtyCol>(select<Is>(cols...), rem)...
                    );
                    set<QtyCol>(slot, resting_qty - rem);
                    rem = 0;
                    return false;
                }
            }(std::index_sequence_for<ColTs...>{});
        });
        return rem;
    }
    
    static constexpr uint32_t COMPACT_LANES = decltype(orders)::MAX_BATCH_LANES;

    uint32_t next_free_slot() const noexcept
    {
        return 64u - std::countl_zero(orders.active_mask);
    }

    bool is_dense() const noexcept
    {
        return orders.active_mask < (1ULL << COMPACT_LANES) || orders.count() > COMPACT_LANES;
    }

    template <size_t IdCol = 0>
        requires(IdCol < sizeof...(ColTs))
    void compact(auto &&on_move)
    {
        uint64_t moved_dst = orders.gather_to(orders, 0, orders.active_mask);
        for (uint32_t slot : BitRange{moved_dst})
            on_move(orders.template get<IdCol>(slot), slot);
    }

    template <size_t IdCol = 0>
        requires(IdCol < sizeof...(ColTs))
    void merge_from(OrderChunk &src, auto &&on_move)
    {
        uint64_t moved = src.orders.gather_to(orders, next_free_slot(), src.orders.active_mask);
        for (uint32_t slot : BitRange{moved})
            on_move(orders.template get<IdCol>(slot), slot);
    }

};

template <size_t MAX_CHUNKS, uint32_t CHUNK_CAP, ColumnElem... ColTs>
using ChunkPool = Slab<int, OrderChunk<CHUNK_CAP, ColTs...>, min_slab_size<int, OrderChunk<CHUNK_CAP, ColTs...>>(MAX_CHUNKS)>;

struct Level3Queue
{
    static constexpr uint32_t INVALID_IDX = UINT32_MAX;

    uint32_t head = INVALID_IDX;
    uint32_t tail = INVALID_IDX;

    constexpr bool empty() const { return head == INVALID_IDX; }
    constexpr bool operator==(const Level3Queue &) const = default;

    constexpr bool is_valid_state() const noexcept
    {
        return (head == INVALID_IDX) == (tail == INVALID_IDX);
    }

    uint32_t push_back(auto &pool, uint32_t idx)
    {
        [[assume(is_valid_state() && idx != INVALID_IDX && idx != head && idx != tail)]];
        pool[idx].prev = tail;
        pool[idx].next = INVALID_IDX;
        (tail != INVALID_IDX ? pool[tail].next : head) = idx;
        tail = idx;
        [[assume(!empty() && is_valid_state())]];
        return idx;
    }

    bool unlink(auto &pool, std::decay_t<decltype(pool)>::value_type &chunk)
    {
        [[assume(!empty() && is_valid_state())]];
        auto [prev, next] = std::pair{chunk.prev, chunk.next};
        (prev != INVALID_IDX ? pool[prev].next : head) = next;
        (next != INVALID_IDX ? pool[next].prev : tail) = prev;
        [[assume(is_valid_state())]];
        return head == INVALID_IDX;
    }

    void for_each_chunk(this auto &&self, auto &chunks, auto &&fn)
    {
        [[assume(self.is_valid_state())]];
        for (uint32_t c = self.head; c != INVALID_IDX;)
        {
            auto &chunk   = chunks[c];
            uint32_t next = chunk.next;
            using RetT    = std::invoke_result_t<decltype(fn), uint32_t, decltype(chunk)>;
            if constexpr (std::is_same_v<RetT, bool>)
            {
                if (!std::forward<decltype(fn)>(fn)(c, chunk))
                    return;
            }
            else
            {
                std::forward<decltype(fn)>(fn)(c, chunk);
            }
            c = next;
        }
    }

    void for_each(this auto &&self, auto &chunks, auto &&fn)
    {
        self.for_each_chunk(chunks, [&](uint32_t c, auto &chunk)
        {
            chunk.for_each([=, &fn](uint32_t slot, auto &&...elems)
            {
                std::forward<decltype(fn)>(fn)(c, slot, std::forward<decltype(elems)>(elems)...);
            });
        });
    }


    template <size_t QtyCol = 0>
    auto consume(auto &pool, auto qty, auto &&on_order)
    {
        if (qty == 0)
            return qty;

        for_each_chunk(pool, [&](uint32_t c, auto &chunk) -> bool
        {
            [[assume(qty > 0 && !chunk.is_empty())]];
            qty = chunk.template consume<QtyCol>(qty, std::forward<decltype(on_order)>(on_order));
            if (chunk.is_empty())
            {
                unlink(pool, chunk);
                pool.deallocate(c);
            }
            return qty > 0;
        });
        return qty;
    }

};

static_assert(FastSimdElem<Level3Queue>);

