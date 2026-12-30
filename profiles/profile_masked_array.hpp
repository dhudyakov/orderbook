#pragma once

#include <cstdint>
#include <functional>
#include <type_traits>

#include "../masked_array.hpp"
#include "profile_common.hpp"

namespace prof_masked_array
{

template <typename T>
constexpr T make_ma_elem(uint32_t i) noexcept
{
    if constexpr (std::is_arithmetic_v<T>)
        return static_cast<T>(10 + i * 2);
    else
        return T{100ULL + i * 10ULL, i};
}

template <uint32_t CAP, ColumnElem... ColTs>
inline void profile_ma()
{
    using Arr = MaskedArray<CAP, ColTs...>;
    constexpr uint32_t INIT_CNT = CAP - 4;
    constexpr uint32_t MID_POS  = INIT_CNT / 2;

    if constexpr (FastSimdElem<ColTs...[0]>)
    {
        static Arr arr;
        arr.clear();
        for (uint32_t i = 0; i < INIT_CNT; ++i)
            arr.append(make_ma_elem<ColTs>(i)...);

        using KeyT = ColTs...[0];
        [[gnu::used]] static std::pair<uint32_t, bool> out{};
        trace_run<"find_hit">(arr, [&](const auto &a) { out = a.template find<0>(make_ma_elem<KeyT>(INIT_CNT - 2), std::less<>{}); });
        trace_run<"find_miss">(arr, [&](const auto &a) { out = a.template find<0>(static_cast<KeyT>(make_ma_elem<KeyT>(INIT_CNT - 2) + 1), std::less<>{}); });
    }

    {
        static Arr arr;
        arr.clear();
        for (uint32_t i = 0; i < INIT_CNT; ++i)
            arr.append(make_ma_elem<ColTs>(i)...);

        const uint64_t init_mask = arr.active_mask;
        trace_run<"insert_mid">(arr, [&](auto &a) {
            a.active_mask = init_mask;
            a.insert(MID_POS, make_ma_elem<ColTs>(MID_POS)...);
        });
    }

    {
        static Arr arr;
        arr.clear();
        for (uint32_t i = 0; i < INIT_CNT; ++i)
            arr.append(make_ma_elem<ColTs>(i)...);

        const uint64_t init_mask = arr.active_mask;
        trace_run<"remove_mid">(arr, [&](auto &a) {
            a.active_mask = init_mask;
            a.remove(MID_POS);
        });
    }


    {
        static Arr src, dst;
        src.clear();
        dst.clear();
        for (uint32_t i = 0; i < INIT_CNT; ++i)
            src.append(make_ma_elem<ColTs>(i)...);

        constexpr uint64_t take_mask = 0b0000'1010'0101'0101'0011ULL;
        trace_run<"gather_to">(src, [&](auto &s) { return s.gather_to(dst, 0, take_mask); });
        trace_run<"self_compact">(src, [&](auto &s) { return s.gather_to(s, 0, take_mask); });
    }

    {
        static Arr src;
        static MaskedArray<64, ColTs...> pool_sc, pool_ex;
        src.clear();
        pool_sc.clear();
        pool_ex.clear();
        for (uint32_t i = 0; i < 8; ++i)
            src.append(make_ma_elem<ColTs>(i)...);

        alignas(64) static constexpr uint32_t unsorted_slots[16]{41, 5, 33, 1, 27, 9, 20, 14};
        __m512i vidx_unsorted = _mm512_load_si512(unsorted_slots);
        trace_run<"scatter_to">(src, [&](auto &s) 
        {
            pool_sc.active_mask = 0;
            s.scatter_to(pool_sc, 0, 8, vidx_unsorted);
        });

        if constexpr (((FastSimdElem<ColTs> && sizeof(ColTs) <= 2) || ...))
        {
            alignas(64) static constexpr uint32_t sorted_slots[16]{1, 5, 9, 14, 20, 27, 33, 41};
            __m512i vidx_sorted = _mm512_load_si512(sorted_slots);
            trace_run<"expand_to">(src, [&](auto &s) 
            {
                pool_ex.active_mask = 0;
                s.expand_to(pool_ex, 0, 8, vidx_sorted);
            });
        }
    }

}

template <typename PriceT, typename LevelData>
inline void profile_bucket_transfers()
{
    using TopArr = MaskedArray<24, PriceT, LevelData>;
    using Bucket = MaskedArray<64, LevelData>;
    constexpr uint32_t BATCH = TopArr::MAX_BATCH_LANES;

    // 1. push_front pattern: TopArr -> Bucket (scatter_to<1>)
    {
        static TopArr src;
        static Bucket bucket;
        src.clear();
        bucket.clear();
        for (uint32_t i = 0; i < BATCH; ++i)
            src.append(make_ma_elem<PriceT>(i), make_ma_elem<LevelData>(i));

        alignas(64) static constexpr uint32_t slots[16]{ 0, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59};
        __m512i vidx = _mm512_load_si512(slots);
        trace_run<"push_scatter">(src, [&](auto &s) 
        {
            bucket.active_mask = 0;
            s.template scatter_to<1>(bucket, 0, BATCH, vidx);
        });
    }

    // 2. pop_front pattern: Bucket -> TopArr (gather_to<1, 0> with synthesized PriceT)
    {
        static Bucket bucket;
        static TopArr dst;
        bucket.clear();
        dst.clear();
        constexpr uint64_t take = (sizeof(PriceT) == 8) ? 0x0080'2008'0200'8103ULL : 0x5555'5555ULL;
        for (uint32_t s : BitRange{take})
            bucket.set(s, make_ma_elem<LevelData>(s));

        using PTr = RegTraits<PriceT>;
        const PriceT base = PriceT{1000};
        trace_run<"pop_gather">(bucket, [&](auto &b) 
        {
            return b.template gather_to<1, 0>(dst, 0, take, Overloaded
                {
                [=](__m512i vslots_u8, uint64_t) -> __m512i {
                    return PTr::add(PTr::set(base), PTr::cvtepu8(vslots_u8));
                },
                [=](uint32_t slot) -> PriceT {
                    return static_cast<PriceT>(base + slot);
                }
            });
        });
    }
}

template <uint32_t CAP, typename ElemT>
inline void profile_gather_regs()
{
    using Arr = MaskedArray<CAP, ElemT>;
    static Arr src, dst;
    src.clear();
    dst.clear();

    for (uint32_t i = 0; i < CAP; ++i)
        src.set(i, static_cast<ElemT>(i + 1));

    constexpr uint32_t LANES    = 64u / sizeof(ElemT);
    constexpr uint32_t NUM_REGS = (CAP + LANES - 1) / LANES;
    uint64_t mask = 0;
    for (uint32_t r = 0; r < NUM_REGS; ++r)
        mask |= (1ULL << (r * LANES)) | (1ULL << std::min<uint32_t>(CAP - 1, (r + 1) * LANES - 1));

    trace_run<"gather_regs">(src, [&](auto &s) { return s.gather_to(dst, 0, mask); });
}

} // namespace prof_masked_array

inline void profile_masked_array()
{
    using namespace prof_masked_array;
    // 1-column SIMD (1B, 2B, 4B, 8B) + Non-SIMD
    profile_ma<64, uint8_t>();
    profile_ma<64, uint16_t>();
    profile_ma<32, uint32_t>();
    profile_ma<24, uint64_t>();
    profile_ma<64, uint64_t>();
    profile_ma<24, NonSimdVal>();

    // 2-column SIMD same size, different sizes, and SIMD + Non-SIMD
    profile_ma<24, uint64_t, uint64_t>();
    profile_ma<32, uint32_t, uint32_t>();
    profile_ma<24, uint64_t, uint32_t>();
    profile_ma<32, uint32_t, uint16_t>();
    profile_ma<24, uint64_t, NonSimdVal>();

    profile_bucket_transfers<uint64_t, uint64_t>();
    profile_bucket_transfers<uint32_t, uint32_t>();
    profile_bucket_transfers<uint64_t, NonSimdVal>();

    // NUM_REGS = 1, 2, 3, 4, 5, 8 (uint64_t)
    profile_gather_regs<8,  uint64_t>();
    profile_gather_regs<16, uint64_t>();
    profile_gather_regs<24, uint64_t>();
    profile_gather_regs<32, uint64_t>();
    profile_gather_regs<40, uint64_t>();
    profile_gather_regs<64, uint64_t>();

    // NUM_REGS = 1, 2, 3, 4 (uint32_t)
    profile_gather_regs<16, uint32_t>();
    profile_gather_regs<32, uint32_t>();
    profile_gather_regs<48, uint32_t>();
    profile_gather_regs<64, uint32_t>();

    // NUM_REGS = 1, 2 (uint16_t) & NUM_REGS = 1 (uint8_t)
    profile_gather_regs<32, uint16_t>();
    profile_gather_regs<64, uint16_t>();
    profile_gather_regs<64, uint8_t>();
}

