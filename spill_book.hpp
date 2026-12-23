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
              (TICK_SIZE << 6) < (1ULL << 52) &&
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
    static constexpr uint32_t IDX_BITS = 20;
    static constexpr uint64_t IDX_MASK = (1ULL << IDX_BITS) - 1;
    static constexpr Compare comp{};

    static inline const auto SLOT_OFFSETS = []() 
    {
        MaskedArray<64, PriceT> arr{};
        for (PriceT i = 0; i < 64; ++i)
        {
            arr.template column<0>().set(i, [i]
            {
                if constexpr (comp(0, 1))
                {
                    return i * TICK_SIZE;
                }
                if constexpr (comp(1, 0))
                {
                    return -(i * TICK_SIZE);
                }
            }());
        }
        arr.active_mask = UINT64_MAX;
        return arr;
    }();

    static constexpr PriceT bucket_base(PriceT bucket_id) 
    {
        PriceT base = bucket_id * (TICK_SIZE << 6);
        if constexpr (comp(0, 1))
            return base;
        if constexpr (comp(1, 0))
            return base + 63 * TICK_SIZE;
    }

    static constexpr std::pair<PriceT, uint32_t> get_bucket(PriceT price)
    {
        if constexpr (TICK_SIZE > 1)
            [[assume(price % TICK_SIZE == 0)]];
        PriceT bucket_id = price / (TICK_SIZE << 6);
        uint32_t slot = [&]()
        {
            PriceT base = bucket_base(bucket_id);
            PriceT diff = [&]
            {
                if constexpr (comp(0, 1))
                    return price - base;
                if constexpr (comp(1, 0))
                    return base - price;
            }();
            if constexpr (TICK_SIZE == 1)
                return diff;
            else
                return diff / TICK_SIZE;
        }();
        [[assume(slot < 64)]];
        return {bucket_id, slot};
    }

    static __m512i div_tick(__m512i vdiff)
    {
        if constexpr (TICK_SIZE == 1)
        {
            return vdiff;
        }
        else
        {
            const __m512i vmagic = _mm512_set1_epi64(((1ULL << 52) + TICK_SIZE - 1) / TICK_SIZE);
            const __m512i vzero = _mm512_setzero_si512();
            if constexpr (sizeof(PriceT) == 8)
            {
                return _mm512_madd52hi_epu64(vzero, vdiff, vmagic);
            }
            if constexpr (sizeof(PriceT) == 4)
            {
                __m512i veven = _mm512_and_si512(vdiff, _mm512_set1_epi64(0xFFFFFFFFULL));
                __m512i vodd = _mm512_srli_epi64(vdiff, 32);
                __m512i qeven = _mm512_madd52hi_epu64(vzero, veven, vmagic);
                __m512i qodd = _mm512_slli_epi64(_mm512_madd52hi_epu64(vzero, vodd, vmagic), 32);
                return _mm512_or_si512(qeven, qodd);
            }
        }
    }

    using HashMap = SimdBucketHashMap<PriceT, uint32_t, Pool::max_size() * 2,
        std::bit_cast<PriceT>(static_cast<RawKeyOf<PriceT>>(~0ULL)),
        std::bit_cast<PriceT>(static_cast<RawKeyOf<PriceT>>(~1ULL)) >;

    Pool &pool;
    BlockHeap<uint64_t, Pool::max_size(), Compare> heap;
    HashMap map;

    static constexpr uint64_t pack(PriceT bucket_id, uint32_t idx) 
    {
        [[assume(idx < Pool::max_size())]];
        [[assume((static_cast<uint64_t>(bucket_id) >> (64 - IDX_BITS)) == 0)]];
        return (static_cast<uint64_t>(bucket_id) << IDX_BITS) | (idx & IDX_MASK);
    }

    static constexpr uint32_t unpack_idx(uint64_t entry) 
    {
        uint32_t idx = static_cast<uint32_t>(entry & IDX_MASK);
        [[assume(idx < Pool::max_size())]];
        return idx;
    }


    auto on_move() 
    {
        return [this](uint64_t entry, uint16_t pos) 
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
        return [&](uint32_t slot)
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


    void add_level(PriceT price, auto &&data) 
    {
        auto [bucket_id, slot] = get_bucket(price);

        uint32_t idx = map.insert(bucket_id, [&]() 
        {
            uint32_t i = pool.allocate(bucket_id);
            heap.push(pack(bucket_id, i), on_move());
            return i;
        });

        pool[idx].levels.set(slot, std::forward<decltype(data)>(data));
    }

    
    template <std::invocable<LevelData &> Fn>
    void update_level(PriceT price, Fn &&fn) 
    {
        auto [bucket_id, slot] = get_bucket(price);

        map.find(bucket_id, [&](uint32_t idx)
        {
            auto &levels = pool[idx].levels;
            if (!levels.contains(slot))
                return;

            levels.template update<0>(slot, std::forward<Fn>(fn));
        });
    }

    template <std::invocable<LevelData &> Fn>
    void insert_or_update_level(PriceT price, Fn &&fn)
    {
        auto [bucket_id, slot] = get_bucket(price);

        uint32_t idx = map.insert(bucket_id, [&]() 
        {
            uint32_t i = pool.allocate(bucket_id);
            heap.push(pack(bucket_id, i), on_move());
            return i;
        });
        
        auto &levels = pool[idx].levels;
        if (!levels.contains(slot)) 
        {
            levels.set(slot, LevelData{});         
        }
        levels.template update<0>(slot, std::forward<Fn>(fn));
    }

    void remove_level(PriceT price) 
    {
        auto [bucket_id, slot] = get_bucket(price);

        map.find(bucket_id, [&](uint32_t idx)
        {
            auto &bucket = pool[idx];
            auto &levels = bucket.levels;
            if (!levels.contains(slot))
                return;

            levels.erase(slot);
            if (levels.is_empty())
            {
                [[assume(bucket.heap_pos < Pool::max_size())]];
                heap.remove(bucket.heap_pos, on_move());
                map.erase(bucket_id);
                pool.deallocate(idx);
            }
        });
    }

    template <typename SrcArray>
    [[gnu::noinline]]
    void push_front(PriceT price, SrcArray &src, uint32_t src_offset, uint32_t count) 
    {
        [[assume(count > 0 && count <= BATCH_LANES)]];
        if constexpr (TICK_SIZE > 1)
            [[assume(price % TICK_SIZE == 0)]];

        auto bucket_id = price / (TICK_SIZE << 6);
        uint32_t idx = map.insert(bucket_id, [&]() 
        {
            uint32_t i = pool.allocate(bucket_id);
            heap.push(pack(bucket_id, i), on_move());
            return i;
        });

        auto pmask = _bzhi_u32(UINT32_MAX, count);
        __m512i vslots = [&]
        { 
            const auto *bytes = reinterpret_cast<const std::byte *>(src.template column<0>().regs) + src_offset * sizeof(PriceT);
            __m512i vprices = PTr::loadu(pmask, bytes);
            __m512i vbase = PTr::set(bucket_base(bucket_id));
            __m512i vdiff = [&]
            {
                if constexpr (comp(0, 1))
                {
                    return PTr::sub(vprices, vbase);
                }
                if constexpr (comp(1, 0))
                {
                    return PTr::sub(vbase, vprices);
                }
            }();
            return div_tick(vdiff);
        }();

        pool[idx].levels.template scatter_from<1, 0>(src, src_offset, count, to_vidx32(vslots, pmask), PTr::slots_to_bitmask(vslots, pmask));
    }


    // Gathers up to needed levels into dst[dst_offset ..] (col 0 = PriceT, col 1 = LevelData)
    template <typename DstLoc, uint32_t DstCap>
    uint32_t pop_up_to(BasicMaskedArray<DstLoc, DstCap, PriceT, LevelData> &dst, uint32_t dst_offset, uint32_t needed)
    {
        if (heap.empty())
            return 0;

        [[assume(needed > 0)]];
        needed = std::min<uint32_t>(needed, BATCH_LANES);

        uint32_t idx = unpack_idx(heap.peek());
        auto &bucket = pool[idx];
        auto &levels = bucket.levels;
        [[assume(levels.active_mask != 0)]];

        uint64_t take = levels.lowest_n_mask(needed);
        [[assume(take != 0)]];

        uint32_t cnt = std::popcount(take);
        auto pmask = _bzhi_u32(UINT32_MAX, cnt);

        levels.template gather_to<0, 1>(dst, dst_offset, take);

       __m512i vslots = PTr::cvtepu8(Avx512Ops<1>::compress(take, Avx512Ops<1>::iota()));

        __m512i voff = [&]() -> __m512i
        {
            if constexpr (TICK_SIZE == 1)
                return vslots;
            else
                return PTr::mullo(vslots, PTr::set(TICK_SIZE));
        }();

        __m512i vbase = PTr::set(bucket_base(bucket.bucket_id));
        __m512i vprices = [&]() -> __m512i
        {
            if constexpr (comp(0, 1))
                return PTr::add(vbase, voff);
            if constexpr (comp(1, 0))
                return PTr::sub(vbase, voff);
        }();

        auto *dst_price_bytes = reinterpret_cast<std::byte *>(dst.template column<0>().regs) + dst_offset * sizeof(PriceT);
        PTr::storeu(dst_price_bytes, pmask, vprices);

        levels.erase_mask(take);
        if (levels.is_empty())
        {
            heap.pop(on_move());
            map.erase(bucket.bucket_id);
            pool.deallocate(idx);
        }

        return cnt;
    }

};
