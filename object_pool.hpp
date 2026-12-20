#pragma once

#include <bit>
#include <memory>
#include <cstddef>
#include <memory>
#include <functional>
#include <type_traits>
#include <utility>
#include <tuple>
#include <ranges>
#include <algorithm>
#include "avx512_ops.hpp"

template <typename ElemT, uint32_t CAPACITY, size_t ColIdx = 0>
struct PoolColumn
{
    alignas(std::max(alignof(ElemT), alignof(uint32_t))) std::byte storage[CAPACITY * sizeof(ElemT)];

    void construct(uint32_t idx, auto &&...args)
    {
        [[assume(idx < CAPACITY)]];
        std::construct_at(
            static_cast<ElemT *>(static_cast<void *>(storage + idx * sizeof(ElemT))),
            std::forward<decltype(args)>(args)...
        );
    }

    void destroy(uint32_t idx)
    {
        [[assume(idx < CAPACITY)]];
        if constexpr (!std::is_trivially_destructible_v<ElemT>)
        {
            std::destroy_at(
                static_cast<ElemT *>(static_cast<void *>(storage + idx * sizeof(ElemT)))
            );
        }
    }

    auto &&get(this auto &&self, uint32_t idx)
    {
        [[assume(idx < CAPACITY)]];
        return std::forward_like<decltype(self)>(
            *static_cast<ElemT *>(static_cast<void *>(const_cast<std::byte *>(self.storage + idx * sizeof(ElemT))))
        );
    }

    void construct_free(uint32_t idx, uint32_t next)
    {
        [[assume(idx < CAPACITY)]];
        std::construct_at(
            static_cast<uint32_t *>(static_cast<void *>(storage + idx * sizeof(ElemT))),
            next
        );
    }

    uint32_t read_free(uint32_t idx)
    {
        [[assume(idx < CAPACITY)]];
        return *static_cast<uint32_t *>(static_cast<void *>(storage + idx * sizeof(ElemT)));
    }
};

template <typename IndexSeq, uint32_t CAPACITY, typename... ElemTs>
struct PoolStorage;

template <size_t... Is, uint32_t CAPACITY, typename... ElemTs>
struct PoolStorage<std::index_sequence<Is...>, CAPACITY, ElemTs...>
    : PoolColumn<ElemTs, CAPACITY, Is>...
{};

template <uint32_t NUM_BLOCKS, uint32_t BLOCK_STRIDE>
struct BlockFreeList
{
    uint32_t free = 0;

    void init(auto &col0)
    {
        for (uint32_t b = 0; b < NUM_BLOCKS; ++b)
        {
            col0.construct_free(b * BLOCK_STRIDE, b + 1);
        }
    }

    uint32_t alloc_block(auto &col0)
    {
        uint32_t b = free;
        [[assume(b <= NUM_BLOCKS)]];
        if (b < NUM_BLOCKS) [[likely]]
        {
            uint32_t next = col0.read_free(b * BLOCK_STRIDE);
            [[assume(next <= NUM_BLOCKS)]];
            free = next;
            return b;
        }
        [] [[noreturn, gnu::cold, gnu::noinline]] ()
        {
            throw std::bad_alloc{};
        }();
    }

    void free_block(auto &col0, uint32_t b)
    {
        [[assume(b < NUM_BLOCKS && free <= NUM_BLOCKS)]];
        col0.construct_free(b * BLOCK_STRIDE, std::exchange(free, b));
    }
};

template <typename T, uint32_t CAPACITY>
    requires (sizeof(T) >= sizeof(uint32_t) && CAPACITY >= 1)
class ObjectPool
{
private:
    PoolColumn<T, CAPACITY>    col_;
    BlockFreeList<CAPACITY, 1> free_list_;

public:
    using value_type = T;

    ObjectPool()
    {
        free_list_.init(col_);
    }

    ObjectPool(const ObjectPool &) = delete;
    ObjectPool &operator=(const ObjectPool &) = delete;

    auto &&operator[](this auto &&self, uint32_t idx) noexcept
    {
        [[assume(idx < CAPACITY)]];
        return std::forward_like<decltype(self)>(self.col_.get(idx));
    }

    template <typename... Args>
        requires std::constructible_from<T, Args...>
    uint32_t allocate(Args &&...args)
    {
        uint32_t idx = free_list_.alloc_block(col_);
        [[assume(idx < CAPACITY)]];
        col_.construct(idx, std::forward<Args>(args)...);
        return idx;
    }

    void deallocate(uint32_t idx)
    {
        [[assume(idx < CAPACITY)]];
        col_.destroy(idx);
        free_list_.free_block(col_, idx);
    }
};

template <uint32_t CAPACITY, uint32_t BLOCK_SIZE, typename... ElemTs>
    requires (sizeof...(ElemTs) > 0 &&
              BLOCK_SIZE >= 8 && BLOCK_SIZE <= 64 && (BLOCK_SIZE & (BLOCK_SIZE - 1)) == 0 &&
              CAPACITY > 0 && (CAPACITY % BLOCK_SIZE == 0) &&
              BLOCK_SIZE * sizeof(ElemTs...[0]) >= sizeof(uint32_t))
class BlockPool
{
public:
    static constexpr uint32_t NUM_BLOCKS  = CAPACITY / BLOCK_SIZE;
    static constexpr uint32_t INVALID_IDX = UINT32_MAX;

private:
    using MaskT = std::tuple_element_t<
        std::countr_zero(BLOCK_SIZE / 8),
        std::tuple<uint8_t, uint16_t, uint32_t, uint64_t>>;


    PoolStorage<std::make_index_sequence<sizeof...(ElemTs)>, CAPACITY, ElemTs...> storage_;
    BlockFreeList<NUM_BLOCKS, BLOCK_SIZE> free_list_;
    MaskT live_mask_[NUM_BLOCKS]{};

    template <size_t Col>
    auto &&column(this auto &&self)
    {
        using ColT = PoolColumn<ElemTs...[Col], CAPACITY, Col>;
        return static_cast<decltype(std::forward_like<decltype(self)>(std::declval<ColT &>()))>(
            self.storage_
        );
    }

    void destroy_row(uint32_t idx)
    {
        [[assume(idx < CAPACITY && is_live(idx))]];
        template for (constexpr size_t I : std::views::iota(0uz, sizeof...(ElemTs)))
        {
            column<I>().destroy(idx);
        }
    }


public:
    BlockPool()
    {
        free_list_.init(column<0>());
    }

    BlockPool(const BlockPool &) = delete;
    BlockPool &operator=(const BlockPool &) = delete;

    ~BlockPool()
        requires (std::is_trivially_destructible_v<ElemTs> && ...)
    = default;

    ~BlockPool()
        requires (!(std::is_trivially_destructible_v<ElemTs> && ...))
    {
        for (uint32_t b = 0; b < NUM_BLOCKS; ++b)
        {
            for (uint32_t slot : BitRange{live_mask_[b]})
            {
                destroy_row(b * BLOCK_SIZE + slot);
            }
        }
    }
    uint32_t allocate(uint32_t prev_idx, auto &&...vals)
        requires (sizeof...(vals) == sizeof...(ElemTs))
    {
        [[assume(prev_idx == INVALID_IDX || (prev_idx < CAPACITY && is_live(prev_idx)))]];
        uint32_t idx = (prev_idx == INVALID_IDX || (prev_idx % BLOCK_SIZE) == BLOCK_SIZE - 1)
            ? (free_list_.alloc_block(column<0>()) * BLOCK_SIZE)
            : (prev_idx + 1);

        [[assume(idx < CAPACITY && !is_live(idx))]];
        live_mask_[idx / BLOCK_SIZE] |= MaskT{1} << (idx % BLOCK_SIZE);

        template for (constexpr size_t I : std::views::iota(0uz, sizeof...(ElemTs)))
        {
            column<I>().construct(idx, std::forward<decltype(vals...[I])>(vals...[I]));
        }
        return idx;
    }

    void deallocate(uint32_t idx)
    {
        [[assume(idx < CAPACITY && is_live(idx))]];
        destroy_row(idx);

        uint32_t b = idx / BLOCK_SIZE;
        live_mask_[b] &= ~(MaskT{1} << (idx % BLOCK_SIZE));

        if (live_mask_[b] == 0)
        {
            free_list_.free_block(column<0>(), b);
        }
    }

    template <size_t Col = 0>
    auto &&get(this auto &&self, uint32_t idx)
    {
        [[assume(idx < CAPACITY && self.is_live(idx))]];
        return self.template column<Col>().get(idx);
    }

    bool is_live(uint32_t idx) const
    {
        [[assume(idx < CAPACITY)]];
        return (live_mask_[idx / BLOCK_SIZE] & (MaskT{1} << (idx % BLOCK_SIZE))) != 0;
    }

};
