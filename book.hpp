#pragma once

#include <utility>
#include <algorithm>
#include <bit>
#include "avx512_ops.hpp"
#include "masked_array.hpp"
#include "spill_book.hpp"

template <
    std::unsigned_integral PriceT,
    ColumnElem LevelData,
    uint32_t TOP_CAPACITY,
    uint32_t MAX_BUCKETS,
    typename Compare,
    uint32_t MAX_SPILL = std::min(RegTraits<PriceT>::LANES, column_batch_lanes<LevelData>()),
    uint32_t REFILL_THRESHOLD = (TOP_CAPACITY > MAX_SPILL + 2) ? (TOP_CAPACITY - MAX_SPILL - 2) : 0>
    requires(
        (sizeof(PriceT) == 4 || sizeof(PriceT) == 8) &&
        (TOP_CAPACITY % RegTraits<PriceT>::LANES == 0) &&
        TOP_CAPACITY <= 64 &&
        (MAX_BUCKETS & (MAX_BUCKETS - 1)) == 0 &&
        MAX_BUCKETS <= (1U << 20) &&
        MAX_SPILL >= 1 &&
        MAX_SPILL <= std::min(RegTraits<PriceT>::LANES, column_batch_lanes<LevelData>()) &&
        REFILL_THRESHOLD <= TOP_CAPACITY - std::min(RegTraits<PriceT>::LANES, column_batch_lanes<LevelData>()))
class Book
{
public:
    using PTr = RegTraits<PriceT>;
    using DTr = RegTraits<LevelData>;
    using Pool = BucketPool<PriceT, LevelData, MAX_BUCKETS>;
    using Top = MaskedArray<TOP_CAPACITY, PriceT, LevelData>;
    using Spill = SpillBook<PriceT, LevelData, MAX_BUCKETS, Compare>;

    static constexpr uint32_t BATCH_LANES = Top::MAX_BATCH_LANES;
    static_assert(TOP_CAPACITY > MAX_SPILL && REFILL_THRESHOLD >= 1,
                  "TOP_CAPACITY must exceed MAX_SPILL so spill_tail never empties top_");

private:
    static constexpr uint32_t P_REGS = TOP_CAPACITY / PTr::LANES;
    static constexpr Compare comp{};

    Top top;
    Spill spill;

    void spill_tail()
    {
        __m512i last_reg = top.template column<0>().regs[P_REGS - 1];
        PriceT worst_p = PTr::lane0(PTr::alignr_right1(last_reg, last_reg));
        auto same_mask = PTr::cmple(~typename PTr::MaskT{0}, _mm512_xor_si512(last_reg, PTr::set(worst_p)), PTr::set(63));
        uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(std::popcount(same_mask)), MAX_SPILL);
        uint32_t offset = TOP_CAPACITY - count;

        spill.push_front(worst_p, top, offset, count);
        top.erase_mask(~_bzhi_u64(UINT64_MAX, offset));
    }

    void maybe_refill()
    {
        uint32_t cnt = top.count();
        if (cnt <= REFILL_THRESHOLD && !spill.empty())
        {
            spill.pop_up_to(top, cnt, BATCH_LANES);
        }
    }


public:
    explicit Book(Pool &pool) : spill(pool) {}

    bool empty() const { return top.is_empty(); }
    PriceT best_price() const { return top.template top<0>(); }
    decltype(auto) best_data() const { return top.template top<1>(); }

    const Top &get_top() const { return top; }
    const Spill &get_spill() const { return spill; }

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
        auto [pos, found] = top.find(price, comp);
        uint32_t cnt      = top.count();

        if (pos < cnt)
        {
            if (found)
            {
                top.template update<1>(pos, std::forward<decltype(fn)>(fn));
            }
            else
            {
                LevelData data{};
                std::forward<decltype(fn)>(fn)(data);
                insert_at(pos, price, data);
            }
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
        uint32_t cnt = top.count();
        if (level_idx < cnt)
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
        if (level_idx < top.count())
        {
            top.template update<1>(level_idx, std::forward<decltype(fn)>(fn));
            return;
        }
        spill.update_level(price, std::forward<decltype(fn)>(fn));
    }


    void remove_at(uint32_t level_idx, PriceT price)
    {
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
        while (!empty())
        {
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
