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
    static_assert(TOP_CAPACITY >= MAX_LANES && (TOP_CAPACITY % MAX_LANES) == 0);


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
        constexpr PriceT BUCKET_SPAN = TICK_SIZE << 6;
        uint32_t last_idx = 63u - std::countl_zero(top.active_mask);
        uint32_t reg_idx  = last_idx / PTr::LANES;
        uint32_t lane_idx = last_idx % PTr::LANES;

        typename PTr::MaskT valid_mask = static_cast<typename PTr::MaskT>(top.active_mask >> (reg_idx * PTr::LANES));
        __m512i last_reg = top.template column<0>().regs[reg_idx];

        __m512i vbids = [&]() noexcept -> __m512i
        {
            if constexpr (std::has_single_bit(BUCKET_SPAN))
                return PTr::srli(last_reg, std::countr_zero(BUCKET_SPAN));
            else
            {
                using Ops64 = Avx512Ops<8>;
                if constexpr (sizeof(PriceT) == 8)
                {
                    constexpr uint64_t MAGIC52 = ((1ULL << 52) + BUCKET_SPAN - 1) / BUCKET_SPAN;
                    return Ops64::madd52hi(Ops64::zero(), last_reg, Ops64::set(MAGIC52));
                }
                if constexpr (sizeof(PriceT) == 4)
                {
                    constexpr uint32_t EXTRA = std::bit_width(BUCKET_SPAN) - 1u;
                    constexpr uint64_t MAGIC = (1ULL << (32u + EXTRA)) / BUCKET_SPAN + 1;
                    const __m512i vmagic = Ops64::set(MAGIC);
                    __m512i qeven = Ops64::srli(_mm512_mul_epu32(last_reg, vmagic), 32u + EXTRA);
                    __m512i qodd  = Ops64::srli(_mm512_mul_epu32(Ops64::srli(last_reg, 32), vmagic), EXTRA);
                    return _mm512_mask_blend_epi32(0xAAAAu, qeven, qodd);
                }
            }
        }();

        __m512i vtarget = PTr::permutexvar(PTr::set(lane_idx), vbids);
        auto same_mask  = PTr::cmpeq(valid_mask, vbids, vtarget);

        uint32_t count  = std::min<uint32_t>(std::popcount(same_mask), MAX_SPILL);
        [[assume(count > 0 && count <= MAX_SPILL)]];
        uint32_t offset = TOP_CAPACITY - count;
        [[assume(offset < TOP_CAPACITY)]];

        spill.push_front(top.template get<0>(last_idx), top, offset, count);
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

    void clear() noexcept
    {
        top.clear();
        spill.clear();
    }

    template <typename... Args>
        requires std::constructible_from<LevelData, Args...>
    void insert(PriceT price, Args &&...args)
    {
        auto [pos, _] = top.find(price, comp);
        insert_at(pos, price, return_value<LevelData>(std::forward<Args>(args)...));
    }

    void update(PriceT price, std::invocable<LevelData &> auto &&fn)
    {
        auto [pos, _] = top.find(price, comp); 
        update_at(pos, price, std::forward<decltype(fn)>(fn));
    }

    void insert_or_update(PriceT price, std::invocable<LevelData &> auto &&fn)
    {
        [[assume(has_dense_top())]];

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

    LevelData remove(PriceT price)
    {
        auto [pos, _] = top.find(price, comp);
        return remove_at(pos, price);
    }
    
    template <std::invocable Fn>
        requires std::convertible_to<std::invoke_result_t<Fn>, LevelData>
    void insert_at(uint32_t level_idx, PriceT price, Fn &&make_data)
    {
        [[assume(has_dense_top())]];

        if (uint32_t cnt = top.count(); level_idx < cnt)
        {
            if (cnt == TOP_CAPACITY)
                spill_tail();
            if (level_idx < top.count())
            {
                top.insert(level_idx, price, std::invoke(std::forward<Fn>(make_data)));
                return;
            }
        }
        else if (level_idx == cnt && cnt < TOP_CAPACITY && (spill.empty() || comp(price, spill.best_price())))
        {
            top.append(price, std::invoke(std::forward<Fn>(make_data)));
            return;
        }

        spill.add_level(price, std::forward<Fn>(make_data));
    }

    template <typename... Args>
        requires std::constructible_from<LevelData, Args...>
    void insert_at(uint32_t level_idx, PriceT price, Args &&...args)
    {
        insert_at(level_idx, price, return_value<LevelData>(std::forward<Args>(args)...));
    }    

    void update_at(uint32_t level_idx, PriceT price, std::invocable<LevelData &> auto &&fn)
    {
        [[assume(has_dense_top() && level_idx <= top.count())]];

        if (level_idx < top.count())
        {
            top.template update<1>(level_idx, std::forward<decltype(fn)>(fn));
            return;
        }
        spill.update_level(price, std::forward<decltype(fn)>(fn));
    }

    LevelData remove_at(uint32_t level_idx, PriceT price)
    {
        [[assume(has_dense_top() && level_idx <= top.count())]];

        if (level_idx < top.count())
        {
            LevelData old = top.template get<1>(level_idx);
            top.remove(level_idx);
            maybe_refill();
            return old;
        }
        spill.remove_level(price);
        return {};
    }

    template <std::invocable<PriceT, LevelData &> ConsumeLevelFn>
        requires std::same_as<std::invoke_result_t<ConsumeLevelFn, PriceT, LevelData &>, std::pair<bool, bool>>
    void sweep(PriceT limit_price, ConsumeLevelFn &&consume_level)
    {
        [[assume(has_dense_top())]];
        if (empty()) [[unlikely]]
            return;

        const uint32_t cnt = top.count();
        uint32_t swept = 0;
        bool stop = false;

        while (swept < cnt)
        {
            PriceT best_p = top.template get<0>(swept);
            if (comp(limit_price, best_p))
            {
                stop = true;
                break;
            }

            std::pair<bool, bool> step{};
            top.template update<1>(swept, [&](LevelData &data)
            {
                step = std::forward<ConsumeLevelFn>(consume_level)(best_p, data);
            });

            auto [level_empty, keep_sweeping] = step;
            if (level_empty)
                ++swept;
            if (!keep_sweeping)
            {
                stop = true;
                break;
            }
        }

        if (swept == 0)
            return;

        if (swept < cnt)
        {
            top.remove(0, swept);
            maybe_refill();
            return;
        }

        top.clear();
        if (!stop)
            spill.sweep(limit_price, std::forward<ConsumeLevelFn>(consume_level));

        while (top.count() <= REFILL_THRESHOLD && !spill.empty())
            spill.pop_front(top, top.count(), BATCH_LANES);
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
