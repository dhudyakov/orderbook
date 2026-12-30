#pragma once


#include <bit>
#include <functional>
#include <algorithm>
#include <utility>
#include <cstddef>
#include "avx512_ops.hpp"
#include "masked_array.hpp"
#include "object_pool.hpp"
#include "block_heap.hpp"
#include "hash_map.hpp"

#include <cassert>
#include <cstring>
template <FastSimdElem PriceT, ColumnElem LevelData>
struct Bucket
{
    using price_type = PriceT;
    using level_type = LevelData;

    rebind_offset_t<OffsetMaskedArray<64, 0, LevelData>, PriceT, uint32_t, MaskedArrayStorage<64, LevelData>> levels{};
    PriceT bucket_id = 0;
    uint32_t heap_pos = 0;
    MaskedArrayStorage<64, LevelData> levels_storage;

    explicit Bucket(PriceT bid = 0) noexcept : bucket_id(bid)
    {
        static_assert(std::meta::offset_of(^^Bucket::levels_storage).bytes == 64);
    }
};

template <size_t MAX_BUCKETS, FastSimdElem PriceT, ColumnElem LevelData>
using BucketPool = Slab<int, Bucket<PriceT, LevelData>, min_slab_size<int, Bucket<PriceT, LevelData>>(MAX_BUCKETS)>;

template <
    typename Pool,
    typename Pool::value_type::price_type TICK_SIZE,
    typename Compare>
    requires (TICK_SIZE >= 1 &&
              (uint64_t(TICK_SIZE) << 6) <= std::min<uint64_t>((1ULL << 52) - 1, std::numeric_limits<typename Pool::value_type::price_type>::max()) &&
              Pool::max_size() >= 1 &&
              Pool::max_size() <= (1uz << 20))
class SpillBook
{
public:
    using BucketT   = typename Pool::value_type;
    using PriceT    = typename BucketT::price_type;
    using LevelData = typename BucketT::level_type;
    using PTr       = RegTraits<PriceT>;
    using DTr       = RegTraits<LevelData>;

    static constexpr uint32_t MAX_BUCKETS = static_cast<uint32_t>(Pool::max_size());
    static constexpr uint32_t BATCH_LANES = std::min(PTr::LANES, DTr::LANES);

private:
    using HeapKey = uint64_t;
    static constexpr uint32_t IDX_BITS      = 20;
    static constexpr uint32_t KEY_BITS      = sizeof(HeapKey) * 8;
    static constexpr HeapKey  IDX_MASK      = (HeapKey{1} << IDX_BITS) - 1;
    static constexpr HeapKey  MAX_BUCKET_ID = (HeapKey{1} << (KEY_BITS - IDX_BITS)) - 1;
    static constexpr PriceT MAX_SLOT = static_cast<PriceT>(decltype(BucketT::levels)::capacity() - 1);

    static constexpr Compare comp{};
    static constexpr HeapKey EMPTY_HEAP_KEY = comp(0, 1) ? ~HeapKey{0} : HeapKey{0};

    static constexpr PriceT bucket_base(PriceT bucket_id) 
    {
        PriceT base = bucket_id * (TICK_SIZE << 6);
        if constexpr (comp(0, 1))
            return base;
        if constexpr (comp(1, 0))
            return base + 63 * TICK_SIZE;
    }

    static constexpr std::pair<PriceT, uint32_t> get_bucket(PriceT price) noexcept
    {
        constexpr PriceT BUCKET_SPAN = TICK_SIZE << 6;
        PriceT bucket_id = price / BUCKET_SPAN;
        uint32_t s = static_cast<uint32_t>((price % BUCKET_SPAN) / TICK_SIZE);
        [[assume(s <= MAX_SLOT)]];

        if constexpr (comp(0, 1))
            return {bucket_id, s};
        if constexpr (comp(1, 0))
            return {bucket_id, static_cast<uint32_t>(MAX_SLOT) - s};
    }


    using HashMap = SimdBucketHashMap<PriceT, uint32_t, Pool::max_size() * 2,
        std::bit_cast<PriceT>(static_cast<RawKeyOf<PriceT>>(~0ULL))>;

    Pool &pool;
    BlockHeap<HeapKey, Pool::max_size(), Compare, EMPTY_HEAP_KEY> heap;
    HashMap map;

    static constexpr HeapKey pack(PriceT bucket_id, uint32_t idx) 
    {
        [[assume(idx < Pool::max_size())]];
        [[assume((static_cast<HeapKey>(bucket_id) >> (KEY_BITS - IDX_BITS)) == 0)]];
        return (static_cast<HeapKey>(bucket_id) << IDX_BITS) | (idx & IDX_MASK);
    }

    static constexpr uint32_t unpack_idx(HeapKey entry) 
    {
        uint32_t idx = static_cast<uint32_t>(entry & IDX_MASK);
        [[assume(idx < Pool::max_size())]];
        return idx;
    }

    auto on_move() 
    {
        return [this](HeapKey entry, uint32_t  pos) 
        {
            pool[unpack_idx(entry)].heap_pos = pos;
        };
    }

    static __m512i to_vidx32(__m512i vslots, auto pmask) 
    {
        if constexpr (sizeof(PriceT) == 8)
            return _mm512_castsi256_si512(_mm512_maskz_cvtepi64_epi32(pmask, vslots));
        if constexpr (sizeof(PriceT) == 4)
            return _mm512_maskz_mov_epi32(pmask, vslots);
    }

public:
    explicit SpillBook(Pool &pool)  : pool(pool) {}

    bool empty() const  { return heap.empty(); }

    PriceT best_price() const 
    {
        [[assume(!heap.empty())]];
        uint32_t idx = unpack_idx(heap.peek());
        [[assume(pool[idx].levels.active_mask != 0)]];
        return [=, this](uint32_t slot)
        {
            auto base = bucket_base(pool[idx].bucket_id);
            if constexpr (comp(0, 1))
            {
                return base + slot * TICK_SIZE;
            }
            if constexpr (comp(1, 0))
            {
                return base - slot * TICK_SIZE;
            }
        }(std::countr_zero(pool[idx].levels.active_mask));
    }

    void clear() noexcept
    {
        while (!heap.empty())
        {
            uint32_t idx = unpack_idx(heap.pop());
            map.erase(pool[idx].bucket_id);
            pool.deallocate(idx);
        }
    }

    template <std::invocable Fn>
        requires std::convertible_to<std::invoke_result_t<Fn>, LevelData>
    void add_level(PriceT price, Fn &&make_data)
    {
        auto [bucket_id, slot] = get_bucket(price);
        if (bucket_id > MAX_BUCKET_ID) [[unlikely]]
            return;

        auto idx = map.insert(bucket_id, [=, this]() -> std::optional<uint32_t>
        {
            if (pool.full()) [[unlikely]]
                return std::nullopt;

            uint32_t i = pool.allocate(bucket_id);
            heap.push(pack(bucket_id, i), on_move());
            return i;
        });
        if (!idx) [[unlikely]]
            return;

        pool[*idx].levels.set(slot, std::invoke(std::forward<Fn>(make_data)));
    }

    template <typename... Args>
        requires std::constructible_from<LevelData, Args...>
    void add_level(PriceT price, Args &&...args)
    {
        add_level(price, return_value<LevelData>(std::forward<Args>(args)...));
    }

    template <std::invocable<LevelData &> Fn>
    void update_level(PriceT price, Fn &&fn)
    {
        auto [bucket_id, slot] = get_bucket(price);

        map.find(bucket_id, [=, this, &fn](uint32_t idx)
        {
            auto &levels = pool[idx].levels;
            [[assume(levels.contains(slot))]];
            levels.template update<0>(slot, std::forward<Fn>(fn));
        });
    }

    template <std::invocable<LevelData &> Fn>
    void insert_or_update_level(PriceT price, Fn &&fn)
    {
        auto [bucket_id, slot] = get_bucket(price);
        if (bucket_id > MAX_BUCKET_ID) [[unlikely]]
            return;

        auto idx = map.insert(bucket_id, [=, this]() -> std::optional<uint32_t>
        {
            if (pool.full()) [[unlikely]]
                return std::nullopt;

            uint32_t i = pool.allocate(bucket_id);
            heap.push(pack(bucket_id, i), on_move());
            return i;
        });
        if (!idx) [[unlikely]]
            return;

        auto &levels = pool[*idx].levels;
        if (!levels.contains(slot))
        {
            LevelData val{};
            std::forward<Fn>(fn)(val);
            levels.set(slot, val);
        }
        else
        {
            levels.template update<0>(slot, std::forward<Fn>(fn));
        }
    }

    void remove_level(PriceT price) 
    {
        auto [bucket_id, slot] = get_bucket(price);

        map.erase(bucket_id, [=, this](uint32_t idx) -> bool
        {
            auto &bucket = pool[idx];
            auto &levels = bucket.levels;
            [[assume(levels.contains(slot))]];

            levels.erase(slot);
            if (levels.is_empty())
            {
                heap.remove(bucket.heap_pos, on_move());
                pool.deallocate(idx);
                return true;
            }
            return false;
        });
    }

    template <typename SrcArray>
    void push_front(PriceT price, SrcArray &src, uint32_t src_offset, uint32_t count) 
    {
        [[assume(count > 0 && count <= BATCH_LANES)]];

        auto bucket_id = get_bucket(price).first;
        if (bucket_id > MAX_BUCKET_ID) [[unlikely]]
            return;

        PriceT base = bucket_base(bucket_id);
        PriceT tail_p = src.template get<0>(src_offset + count - 1);
        PriceT tail_diff = comp(0, 1) ? (tail_p - base) : (base - tail_p);
        constexpr PriceT MAX_DIFF = static_cast<PriceT>(MAX_SLOT * TICK_SIZE);
        if (tail_diff > MAX_DIFF) [[unlikely]]
            return;

        auto idx = map.insert(bucket_id, [=, this]() -> std::optional<uint32_t>
        {
            if (pool.full()) [[unlikely]]
                return std::nullopt;
            uint32_t i = pool.allocate(bucket_id);
            heap.push(pack(bucket_id, i), on_move());
            return i;
        });
        if (!idx) [[unlikely]]
            return;

        auto pmask = _bzhi_u32(UINT32_MAX, count);
        auto vdiff = [=, &src]
        {
            const auto *bytes = reinterpret_cast<const std::byte *>(src.template column<0>().regs) + src_offset * sizeof(PriceT);
            auto vprices = PTr::loadu(pmask, bytes);
            auto vbase = PTr::set(base);

            if constexpr (comp(0, 1))
                return PTr::sub(vprices, vbase);
            if constexpr (comp(1, 0))
                return PTr::sub(vbase, vprices);
        }();
        auto vslots = [=]
        {
            if constexpr (TICK_SIZE == 1)
                return vdiff;
            else if constexpr (std::has_single_bit(TICK_SIZE))
                return PTr::srli(vdiff, std::countr_zero(TICK_SIZE));
            else
            {
                using Ops64 = Avx512Ops<8>;

                if constexpr (sizeof(PriceT) == 8)
                {
                    constexpr uint64_t MAGIC52= ((1ULL << 52) + TICK_SIZE - 1) / TICK_SIZE;
                    const __m512i vmagic = Ops64::set(MAGIC52);
                    return Ops64::madd52hi(Ops64::zero(), vdiff, vmagic);
                }
                if constexpr (sizeof(PriceT) == 4)
                {
                    constexpr uint64_t MAGIC32 = ((1ULL << 32) + TICK_SIZE - 1) / TICK_SIZE;
                    const __m512i vmagic = Ops64::set(MAGIC32);
                    __m512i qeven = Ops64::srli(_mm512_mul_epu32(vdiff, vmagic), 32);
                    __m512i qodd  = _mm512_mul_epu32(Ops64::srli(vdiff, 32), vmagic);
                    return _mm512_mask_blend_epi32(0xAAAAu, qeven, qodd);
                }
            }
        }();

        src.template expand_to<1>(pool[*idx].levels, src_offset, count, to_vidx32(vslots, pmask));
    }


     // Gathers up to needed levels into dst[dst_offset ..] (col 0 = PriceT, col 1 = LevelData)
    template <typename DstLoc, uint32_t DstCap>
    uint32_t pop_front(BasicMaskedArray<DstLoc, DstCap, PriceT, LevelData> &dst, uint32_t dst_offset, uint32_t needed)
    {
        if (heap.empty()) [[unlikely]]
            return 0;

        [[assume(needed > 0)]];
        needed = std::min<uint32_t>(needed, BATCH_LANES);

        uint32_t idx = unpack_idx(heap.peek());
        auto &bucket = pool[idx];
        auto &levels = bucket.levels;
        [[assume(levels.active_mask != 0)]];

        uint64_t take = levels.lowest_n_mask(needed);
        [[assume(take != 0)]];

        const PriceT base = bucket_base(bucket.bucket_id);
        levels.template gather_to<1, 0>(dst, dst_offset, take, Overloaded
        {
            [=](__m512i vslots_u8, uint64_t) -> __m512i
            {
                auto vslots = PTr::cvtepu8(vslots_u8);
                auto voff   = (TICK_SIZE == 1) ? vslots : PTr::mullo(vslots, PTr::set(TICK_SIZE));
                if constexpr (comp(0, 1))
                    return PTr::add(PTr::set(base), voff);
                else
                    return PTr::sub(PTr::set(base), voff);
            },
            [=](uint32_t slot) -> PriceT
            {
                if constexpr (comp(0, 1))
                    return static_cast<PriceT>(base + slot * TICK_SIZE);
                else
                    return static_cast<PriceT>(base - slot * TICK_SIZE);
            }
        });

        levels.erase_mask(take);
        if (levels.is_empty())
        {
            heap.pop(on_move());
            map.erase(bucket.bucket_id);
            pool.deallocate(idx);
        }
        return std::popcount(take);
    }
    
    template <std::invocable<PriceT, LevelData &> ConsumeLevelFn>
        requires std::same_as<std::invoke_result_t<ConsumeLevelFn, PriceT, LevelData &>, std::pair<bool, bool>>
    void sweep(PriceT limit_price, ConsumeLevelFn &&consume_level)
    {
        while (!heap.empty())
        {
            uint32_t idx = unpack_idx(heap.peek());
            auto &bucket = pool[idx];
            auto &levels = bucket.levels;
            [[assume(levels.active_mask != 0)]];

            const PriceT base = bucket_base(bucket.bucket_id);
            bool stop         = false;

            for (uint32_t slot : BitRange{levels.active_mask})
            {
                PriceT price = comp(0, 1)
                                   ? static_cast<PriceT>(base + slot * TICK_SIZE)
                                   : static_cast<PriceT>(base - slot * TICK_SIZE);

                if (comp(limit_price, price))
                {
                    stop = true;
                    break;
                }

                std::pair<bool, bool> step{};
                levels.template update<0>(slot, [&](LevelData &data)
                {
                    step = std::forward<ConsumeLevelFn>(consume_level)(price, data);
                });

                if (step.first)
                    levels.erase(slot);
                if (!step.second)
                {
                    stop = true;
                    break;
                }
            }

            if (levels.is_empty())
            {
                heap.pop(on_move());
                map.erase(bucket.bucket_id);
                pool.deallocate(idx);
            }

            if (stop)
                break;
        }
    }

};
