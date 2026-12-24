#pragma once

#include <utility>
#include <algorithm>
#include <bit>
#include "avx512_ops.hpp"
#include "masked_array.hpp"
#include "spill_book.hpp"

template <
    typename Pool,
    typename Pool::value_type::price_type TICK_SIZE,
    typename TopLocator,
    uint32_t MIN_LEVELS,
    typename Compare>
    requires (MIN_LEVELS >= 1)
class BasicBook
{
public:
    using Self = BasicBook;

    using BucketT     = typename Pool::value_type;
    using PriceT      = typename BucketT::price_type;
    using LevelData   = typename BucketT::level_type;
    using CompareType = Compare;
    using PTr         = RegTraits<PriceT>;
    using DTr         = RegTraits<LevelData>;


    static constexpr uint32_t BATCH_LANES       = std::min(PTr::LANES, DTr::LANES);
    static constexpr uint32_t MAX_LANES         = std::max(PTr::LANES, DTr::LANES);
    static constexpr uint32_t GUARANTEED_LEVELS = align_up(MIN_LEVELS, BATCH_LANES);
    static constexpr uint32_t TOP_CAPACITY      = align_up(GUARANTEED_LEVELS + BATCH_LANES, MAX_LANES);
    static constexpr uint32_t MAX_SPILL         = BATCH_LANES;
    static constexpr uint32_t REFILL_THRESHOLD  = TOP_CAPACITY - BATCH_LANES;


    static_assert(TOP_CAPACITY <= 64, "Rounded MIN_LEVELS + one spill register cannot exceed 64 lanes");


    using Top   = BasicMaskedArray<TopLocator, TOP_CAPACITY, PriceT, LevelData>;
    using Spill = SpillBook<Pool, TICK_SIZE, Compare>;

    constexpr bool has_dense_top() const noexcept
    {
        if constexpr (TOP_CAPACITY == 64)
            return top.active_mask == UINT64_MAX || std::has_single_bit(top.active_mask + 1);
        else
            return (top.active_mask >> TOP_CAPACITY) == 0 && std::has_single_bit(top.active_mask + 1);
    }


protected:
    static constexpr uint32_t P_REGS = TOP_CAPACITY / PTr::LANES;
    static constexpr Compare comp{};

    Top top;
    Spill spill;

public:

    void spill_tail()
    {
        [[assume(has_dense_top() && top.count() == TOP_CAPACITY)]];
        __m512i last_reg = top.template column<0>().regs[P_REGS - 1];
        PriceT worst_p = PTr::lane0(PTr::alignr_right1(last_reg, last_reg));
        if constexpr (TICK_SIZE > 1)
            [[assume(worst_p % TICK_SIZE == 0)]];
        
        auto same_mask = [&]
        {
            PriceT bucket_id = worst_p / (TICK_SIZE << 6);
            if constexpr (comp(0, 1))
            {
                PriceT lo = bucket_id * (TICK_SIZE << 6);
                return PTr::cmple(~typename PTr::MaskT{0}, PTr::set(lo), last_reg);
            }
            if constexpr (comp(1, 0))
            {
                PriceT hi = (bucket_id + 1) * (TICK_SIZE << 6) - TICK_SIZE;
                return PTr::cmple(~typename PTr::MaskT{0}, last_reg, PTr::set(hi));
            }
        }();
        uint32_t count = std::min<uint32_t>(std::popcount(same_mask), MAX_SPILL);
        [[assume(count > 0 && count <= MAX_SPILL)]];
        uint32_t offset = TOP_CAPACITY - count;
        [[assume(offset < TOP_CAPACITY)]];

        spill.push_front(worst_p, top, offset, count);
        top.erase_mask(~_bzhi_u64(UINT64_MAX, offset));
        [[assume(has_dense_top())]];
    }

    void maybe_refill()
    {
        [[assume(has_dense_top())]];
        uint32_t cnt = top.count();
        if (cnt <= REFILL_THRESHOLD && !spill.empty())
        {
            [[assume(cnt + BATCH_LANES <= TOP_CAPACITY)]];
            spill.pop_front(top, cnt, BATCH_LANES);
            [[assume(has_dense_top())]];
        }
    }

    template <typename... TopArgs>
        requires std::constructible_from<Top, TopArgs...>
    explicit BasicBook(Pool &pool, TopArgs &&...top_args) noexcept(std::is_nothrow_constructible_v<Top, TopArgs...>)
        : top(std::forward<TopArgs>(top_args)...), spill(pool)
    {
    }

    bool empty() const { return top.is_empty(); }
    PriceT best_price() const { [[assume(!empty() && has_dense_top())]]; return top.template top<0>(); }
    decltype(auto) best_data() const { [[assume(!empty() && has_dense_top())]]; return top.template top<1>(); }

    const Top &get_top() const { return top; }
    const Spill &get_spill() const { return spill; }

    bool is_top(PriceT price) const noexcept
    {
        return top.template find<0>(price, comp).second;
    }

    void insert(PriceT price, LevelData data)
    {
        auto [pos, _] = top.find(price, comp);
        insert_at(pos, price, data);
    }

    void update(PriceT price, std::invocable<LevelData &> auto &&fn)
    {
        auto [pos, _] = top.find(price, comp); 
        update_at(pos, price, std::forward<decltype(fn)>(fn));
    }

    void insert_or_update(PriceT price, std::invocable<LevelData &> auto &&fn)
    {
        [[assume(has_dense_top())]];
        if constexpr (TICK_SIZE > 1)
            [[assume(price % TICK_SIZE == 0)]];

        auto [pos, found] = top.find(price, comp);
        if (found)
        {
            top.template update<1>(pos, std::forward<decltype(fn)>(fn));
            return;
        }

        uint32_t cnt = top.count();
        [[assume(pos <= cnt)]];

        if (pos < cnt)
        {
            LevelData data{};
            std::forward<decltype(fn)>(fn)(data);
            if (cnt == TOP_CAPACITY) [[unlikely]]
                spill_tail();
            if (pos < top.count())
            {
                top.insert(pos, price, data);
                return;
            }
            spill.add_level(price, data);
            return;
        }

        if (cnt < TOP_CAPACITY && (spill.empty() || comp(price, spill.best_price())))
        {
            LevelData data{};
            std::forward<decltype(fn)>(fn)(data);
            top.append(price, data);
            return;
        }

        spill.insert_or_update_level(price, std::forward<decltype(fn)>(fn));
    }

    void remove(PriceT price)
    {
        auto [pos, _] = top.find(price, comp); 
        remove_at(pos, price);
    }
    
    void insert_at(uint32_t level_idx, PriceT price, LevelData data)
    {
        [[assume(has_dense_top())]];
        if constexpr (TICK_SIZE > 1)
            [[assume(price % TICK_SIZE == 0)]];

        if (uint32_t cnt = top.count(); level_idx < cnt)
        {
            if (cnt == TOP_CAPACITY)
                spill_tail();
            if (level_idx < top.count())
            {
                top.insert(level_idx, price, data);
                return;
            }
        }
        else if (level_idx == cnt && cnt < TOP_CAPACITY && (spill.empty() || comp(price, spill.best_price())))
        {
            top.append(price, data);
            return;
        }

        spill.add_level(price, data);
    }

    void update_at(uint32_t level_idx, PriceT price, std::invocable<LevelData &> auto &&fn)
    {
        [[assume(has_dense_top() && level_idx <= top.count())]];
        if constexpr (TICK_SIZE > 1)
            [[assume(price % TICK_SIZE == 0)]];

        if (level_idx < top.count())
        {
            top.template update<1>(level_idx, std::forward<decltype(fn)>(fn));
            return;
        }
        spill.update_level(price, std::forward<decltype(fn)>(fn));
    }

    void remove_at(uint32_t level_idx, PriceT price)
    {
        [[assume(has_dense_top() && level_idx <= top.count())]];
        if constexpr (TICK_SIZE > 1)
            [[assume(price % TICK_SIZE == 0)]];

        if (level_idx < top.count())
        {
            top.remove(level_idx);
            maybe_refill();
            return;
        }
        spill.remove_level(price);
    }

    template <std::invocable<PriceT, LevelData &> ConsumeLevelFn>
        requires std::same_as<std::invoke_result_t<ConsumeLevelFn, PriceT, LevelData &>, std::pair<bool, bool>>
    void sweep(PriceT limit_price, ConsumeLevelFn &&consume_level)
    {
        [[assume(has_dense_top())]];
        if constexpr (TICK_SIZE > 1)
            [[assume(limit_price % TICK_SIZE == 0)]];

        while (!empty())
        {
            [[assume(has_dense_top())]];
            PriceT best_p = best_price();
            if (comp(limit_price, best_p)) 
            {
                break;
            }
            
            std::pair<bool, bool> step{};
            top.template update<1>(0, [&](LevelData &data)
            { 
                step = std::forward<ConsumeLevelFn>(consume_level)(best_p, data); 
            });

            auto [level_empty, keep_sweeping] = step;
            if (level_empty)
            {
                top.remove(0);
                maybe_refill();
            }
            if (!keep_sweeping)
            {
                break;
            }
        }
    }
};

template <
    typename Pool,
    typename Pool::value_type::price_type TICK_SIZE,
    uint32_t MIN_LEVELS,
    typename Compare>
class Book : public rebind_offset_t<
    BasicBook<Pool, TICK_SIZE, StorageOffset<0>, MIN_LEVELS, Compare>,
    MaskedStorage<std::make_index_sequence<2uz>, BasicBook<Pool, TICK_SIZE, StorageOffset<0>, MIN_LEVELS, Compare>::TOP_CAPACITY,
                  typename Pool::value_type::price_type,
                  typename Pool::value_type::level_type>>
{
    static constexpr uint32_t TOP_CAPACITY = BasicBook<Pool, TICK_SIZE, StorageOffset<0>, MIN_LEVELS, Compare>::TOP_CAPACITY;
    MaskedArrayStorage<TOP_CAPACITY, typename Pool::value_type::price_type, typename Pool::value_type::level_type> top_storage;

public:
    explicit Book(Pool &pool) noexcept
        : Book::Self(pool)
    {
        static_assert(has_valid_storage_offset(^^Book::top, ^^Book::top_storage));
    }
};
