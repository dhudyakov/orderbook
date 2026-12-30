#pragma once

#include <cstdint>
#include <concepts>
#include <bit>
#include <array>
#include <tuple>
#include <immintrin.h>

template <typename T>
concept RegElem = std::is_trivially_copyable_v<T> && (sizeof(T) == 4 || sizeof(T) == 8);

template <size_t ElemBytes>
struct Avx512Ops;

template <>
struct Avx512Ops<8> 
{
    using RawT = uint64_t;
    using MaskT = __mmask8;
    static constexpr uint32_t LANES = 8;

    static __m512i zero() noexcept { return _mm512_setzero_si512(); }
    static __m512i all_ones() noexcept { return _mm512_set1_epi64(-1LL); }
    static __m512i iota() noexcept
    {
        return set([](auto i) noexcept { return i; });
    }

    template <typename Fn>
        requires std::invocable<Fn, uint64_t>
    static __m512i set(Fn &&fn) noexcept
    {
        return [&]<size_t... Is>(std::index_sequence<Is...>) noexcept
        {
            return _mm512_set_epi64(static_cast<uint64_t>(fn(static_cast<uint32_t>(7 - Is)))...);
        }(std::make_index_sequence<8>{});
    }

    template <std::convertible_to<uint64_t> T>
    static __m512i set(const std::array<T, 8> &arr) noexcept
    {
        return set([&](auto i) noexcept { return arr.data()[i]; });
    }

    template <std::convertible_to<uint64_t>... Ts>
        requires (sizeof...(Ts) == 8)
    static __m512i set(Ts... e) noexcept
    {
        return set(std::array{static_cast<uint64_t>(e)...});
    }


    static __m512i set(uint64_t v) noexcept { return _mm512_set1_epi64(v); }
    static __m512i set(MaskT k, uint64_t v) noexcept { return _mm512_maskz_set1_epi64(k, v); }
    static __m512i set(__m512i src, MaskT k, uint64_t v) noexcept { return _mm512_mask_set1_epi64(src, k, v); }
    static __m512i set(__m512i src, MaskT k, __m512i vbcast) noexcept  { return blend(k, src, vbcast); }

    static __m512i add(__m512i a, __m512i b) noexcept { return _mm512_add_epi64(a, b); }
    static __m512i add(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_add_epi64(k, a, b); }
    static __m512i add(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_add_epi64(src, k, a, b); }

    static __m512i sub(__m512i a, __m512i b) noexcept { return _mm512_sub_epi64(a, b); }
    static __m512i sub(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_sub_epi64(k, a, b); }
    static __m512i sub(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_sub_epi64(src, k, a, b); }

    static __m512i mullo(__m512i a, __m512i b) noexcept { return _mm512_mullo_epi64(a, b); }
    static __m512i mullo(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_mullo_epi64(src, k, a, b); }
    static __m512i mullo(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_mullo_epi64(k, a, b); }

    static __m512i cvtepu8(__m512i vbytes) noexcept { return _mm512_cvtepu8_epi64(_mm512_castsi512_si128(vbytes)); }
    static __m512i cvtepu8(MaskT k, __m512i vbytes) noexcept { return _mm512_maskz_cvtepu8_epi64(k, _mm512_castsi512_si128(vbytes)); }

    static __m512i cvtepu32(__m512i v) noexcept { return _mm512_cvtepu32_epi64(_mm512_castsi512_si256(v)); }
    static __m512i cvtepu32(MaskT k, __m512i v) noexcept { return _mm512_maskz_cvtepu32_epi64(k, _mm512_castsi512_si256(v)); }
    static __m512i cvtepu32(__m512i src, MaskT k, __m512i v) noexcept { return _mm512_mask_cvtepu32_epi64(src, k, _mm512_castsi512_si256(v)); }    
    
    static __m512i min(__m512i a, __m512i b) noexcept { return _mm512_min_epu64(a, b); }
    static __m512i min(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_min_epu64(k, a, b); }
    static __m512i min(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_min_epu64(src, k, a, b); }

    static __m512i max(__m512i a, __m512i b) noexcept { return _mm512_max_epu64(a, b); }
    static __m512i max(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_max_epu64(k, a, b); }
    static __m512i max(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_max_epu64(src, k, a, b); }

    static __m512i bit_and(__m512i a, __m512i b) noexcept { return _mm512_and_si512(a, b); }
    static __m512i bit_and(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_and_epi64(k, a, b); }
    static __m512i bit_and(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_and_epi64(src, k, a, b); }

    static __m512i bit_or(__m512i a, __m512i b) noexcept { return _mm512_or_si512(a, b); }
    static __m512i bit_or(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_or_epi64(k, a, b); }
    static __m512i bit_or(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_or_epi64(src, k, a, b); }

    static __m512i bit_xor(__m512i a, __m512i b) noexcept { return _mm512_xor_si512(a, b); }
    static __m512i bit_xor(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_xor_epi64(k, a, b); }
    static __m512i bit_xor(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_xor_epi64(src, k, a, b); }

    static __m512i sllv(__m512i v, __m512i cnt) noexcept { return _mm512_sllv_epi64(v, cnt); }
    static __m512i sllv(MaskT k, __m512i v, __m512i cnt) noexcept { return _mm512_maskz_sllv_epi64(k, v, cnt); }
    static __m512i sllv(__m512i src, MaskT k, __m512i v, __m512i cnt) noexcept { return _mm512_mask_sllv_epi64(src, k, v, cnt); }

    static __m512i srlv(__m512i v, __m512i cnt) noexcept { return _mm512_srlv_epi64(v, cnt); }
    static __m512i srlv(MaskT k, __m512i v, __m512i cnt) noexcept { return _mm512_maskz_srlv_epi64(k, v, cnt); }
    static __m512i srlv(__m512i src, MaskT k, __m512i v, __m512i cnt) noexcept { return _mm512_mask_srlv_epi64(src, k, v, cnt); }

    static __m512i slli(__m512i v, unsigned int imm) noexcept { return _mm512_slli_epi64(v, imm); }
    static __m512i slli(MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_maskz_slli_epi64(k, v, imm); }
    static __m512i slli(__m512i src, MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_mask_slli_epi64(src, k, v, imm); }

    static __m512i srli(__m512i v, unsigned int imm) noexcept { return _mm512_srli_epi64(v, imm); }
    static __m512i srli(MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_maskz_srli_epi64(k, v, imm); }
    static __m512i srli(__m512i src, MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_mask_srli_epi64(src, k, v, imm); }

    static MaskT cmpeq(__m512i a, __m512i b) noexcept { return _mm512_cmpeq_epu64_mask(a, b); }
    static MaskT cmpeq(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpeq_epu64_mask(k, a, b); }

    static MaskT cmpne(__m512i a, __m512i b) noexcept { return _mm512_cmpneq_epu64_mask(a, b); }
    static MaskT cmpne(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpneq_epu64_mask(k, a, b); }

    static MaskT cmple(__m512i a, __m512i b) noexcept { return _mm512_cmple_epu64_mask(a, b); }
    static MaskT cmple(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmple_epu64_mask(k, a, b); }

    static MaskT cmpge(__m512i a, __m512i b) noexcept { return _mm512_cmpge_epu64_mask(a, b); }
    static MaskT cmpge(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpge_epu64_mask(k, a, b); }

    static MaskT cmplt(__m512i a, __m512i b) noexcept { return _mm512_cmplt_epu64_mask(a, b); }
    static MaskT cmplt(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmplt_epu64_mask(k, a, b); }

    static MaskT cmpgt(__m512i a, __m512i b) noexcept { return _mm512_cmpgt_epu64_mask(a, b); }
    static MaskT cmpgt(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpgt_epu64_mask(k, a, b); }

    static __m512i blend(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_blend_epi64(k, a, b); }

    static uint64_t lane0(__m512i v) noexcept { return _mm_cvtsi128_si64(_mm512_castsi512_si128(v)); }

    static uint64_t get_lane(__m512i v, uint32_t lane) noexcept { return lane0(_mm512_permutexvar_epi64(_mm512_castsi128_si512(_mm_cvtsi32_si128(lane)), v));}

    static __m512i set_lane(__m512i v, uint32_t lane, uint64_t val) noexcept { return set(v, _cvtu32_mask8(1U << lane), val); }
    static __m512i set_lane(__m512i v, uint32_t lane, __m512i vbcast) noexcept { return blend(_cvtu32_mask8(1U << lane), v, vbcast); }

    static __m512i alignr_right(__m512i cur, __m512i prev, auto n = std::cw<1>) noexcept { return _mm512_alignr_epi64(cur, prev, 8 - n); }
    static __m512i alignr_right(__m512i cur, MaskT k, __m512i prev, auto n = std::cw<1>) noexcept { return _mm512_mask_alignr_epi64(cur, k, cur, prev, 8 - n); }


    static __m512i alignr_right1(__m512i cur, __m512i prev) noexcept { return alignr_right(cur, prev, std::cw<1>); }
    static __m512i alignr_right1(__m512i cur, MaskT k, __m512i prev) noexcept { return alignr_right(cur, k, prev, std::cw<1>); }

    static __m512i alignr_left(__m512i cur, __m512i next, auto n = std::cw<1>) noexcept { return _mm512_alignr_epi64(next, cur, n); }
    static __m512i alignr_left(__m512i cur, MaskT k, __m512i next, auto n = std::cw<1>) noexcept { return _mm512_mask_alignr_epi64(cur, k, next, cur, n); }

    static __m512i alignr_left1(__m512i cur, __m512i next) noexcept { return alignr_left(cur, next, std::cw<1>); }
    static __m512i alignr_left1(__m512i cur, MaskT k, __m512i next) noexcept { return alignr_left(cur, k, next, std::cw<1>); }


    static __m512i compress(MaskT k, __m512i v) noexcept { return _mm512_maskz_compress_epi64(k, v); }
    static __m512i compress(__m512i src, MaskT k, __m512i v) noexcept { return _mm512_mask_compress_epi64(src, k, v); }

    static __m512i expand(MaskT k, __m512i v) noexcept { return _mm512_maskz_expand_epi64(k, v); }
    static __m512i expand(__m512i src, MaskT k, __m512i v) noexcept { return _mm512_mask_expand_epi64(src, k, v); }

    static __m512i load(const void *addr) noexcept { return _mm512_load_si512(addr); }
    static __m512i load(MaskT k, const void *addr) noexcept { return _mm512_maskz_load_epi64(k, addr); }
    static __m512i load(__m512i src, MaskT k, const void *addr) noexcept { return _mm512_mask_load_epi64(src, k, addr); }

    static __m512i loadu(const void *addr) noexcept { return _mm512_loadu_si512(addr); }
    static __m512i loadu(MaskT k, const void *addr) noexcept { return _mm512_maskz_loadu_epi64(k, addr); }
    static __m512i loadu(__m512i src, MaskT k, const void *addr) noexcept { return _mm512_mask_loadu_epi64(src, k, addr); }

    static void store(void *addr, __m512i v) noexcept { _mm512_store_si512(addr, v); }
    static void store(void *addr, MaskT k, __m512i v) noexcept { _mm512_mask_store_epi64(addr, k, v); }

    static void storeu(void *addr, __m512i v) noexcept { _mm512_storeu_si512(addr, v); }
    static void storeu(void *addr, MaskT k, __m512i v) noexcept { _mm512_mask_storeu_epi64(addr, k, v); }

    template <int SCALE = 8>
    static __m512i gather(MaskT k, __m512i vidx32, const void *base) noexcept
    {
        return _mm512_mask_i32gather_epi64(zero(), k, _mm512_castsi512_si256(vidx32), base, SCALE);
    }

    template <int SCALE = 8>
    static __m512i gather(__m512i src, MaskT k, __m512i vidx32, const void *base) noexcept
    {
        return _mm512_mask_i32gather_epi64(src, k, _mm512_castsi512_si256(vidx32), base, SCALE);
    }

    template <int SCALE = 1>
    static __m512i gather_u32_to_u64(__m512i src, MaskT k, __m512i vidx32, const void *base) noexcept
    {
        __m256i g = _mm256_mmask_i32gather_epi32(_mm256_setzero_si256(), k, _mm512_castsi512_si256(vidx32), base, SCALE);
        return _mm512_mask_cvtepu32_epi64(src, k, g);
    }

    static void scatter(void *base, MaskT k, __m512i vidx32, __m512i vdata) noexcept
    {
        _mm512_mask_i32scatter_epi64(base, k, _mm512_castsi512_si256(vidx32), vdata, 8);
    }

    static void expand(void *base, MaskT k, __m512i vidx, __m512i vdata) noexcept
    {
        scatter(base, k, vidx, vdata);
    }

    static uint64_t reduce_add(__m512i v) noexcept { return _mm512_reduce_add_epi64(v); }
    static uint64_t reduce_add(MaskT k, __m512i v) noexcept { return _mm512_mask_reduce_add_epi64(k, v); }
    static __m128i  vreduce_add(__m512i v) noexcept
    {
        __m256i s256  = _mm256_add_epi64(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
        __m128i s128  = _mm_add_epi64(_mm256_castsi256_si128(s256), _mm256_extracti64x2_epi64(s256, 1));
        __m128i sum   = _mm_add_epi64(s128, _mm_bsrli_si128(s128, 8));
        return sum;
    }

    static uint64_t reduce_or(__m512i v) noexcept { return _mm512_reduce_or_epi64(v); }
    static uint64_t reduce_or(MaskT k, __m512i v) noexcept { return _mm512_mask_reduce_or_epi64(k, v); }

    static uint64_t reduce_min(__m512i v) noexcept { return _mm512_reduce_min_epu64(v); }
    static uint64_t reduce_min(MaskT k, __m512i v) noexcept { return _mm512_mask_reduce_min_epu64(k, v); }
    static __m512i vreduce_min(__m512i v) noexcept
    {
        __m256i m256  = _mm256_min_epu64(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
        __m128i m128  = _mm_min_epu64(_mm256_castsi256_si128(m256), _mm256_extracti64x2_epi64(m256, 1));
        __m128i m64   = _mm_min_epu64(m128, _mm_bsrli_si128(m128, 8));
        return _mm512_broadcastq_epi64(m64);
    }

    static uint64_t reduce_max(__m512i v) noexcept { return _mm512_reduce_max_epu64(v); }
    static uint64_t reduce_max(MaskT k, __m512i v) noexcept { return _mm512_mask_reduce_max_epu64(k, v); }
    static __m512i vreduce_max(__m512i v) noexcept
    {
        __m256i m256  = _mm256_max_epu64(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
        __m128i m128  = _mm_max_epu64(_mm256_castsi256_si128(m256), _mm256_extracti64x2_epi64(m256, 1));
        __m128i m64   = _mm_max_epu64(m128, _mm_bsrli_si128(m128, 8));
        return _mm512_broadcastq_epi64(m64);
    }

    static __m512i madd52hi(__m512i acc, __m512i a, __m512i b) noexcept { return _mm512_madd52hi_epu64(acc, a, b); }
    static __m512i madd52hi(MaskT k, __m512i acc, __m512i a, __m512i b) noexcept { return _mm512_maskz_madd52hi_epu64(k, acc, a, b); }
    static __m512i madd52hi(__m512i acc, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_madd52hi_epu64(acc, k, a, b); }

    static __m512i permutexvar(__m512i idx, __m512i v) noexcept { return _mm512_permutexvar_epi64(idx, v); }
    static __m512i permutexvar(MaskT k, __m512i idx, __m512i v) noexcept { return _mm512_maskz_permutexvar_epi64(k, idx, v); }
    static __m512i permutexvar(__m512i src, MaskT k, __m512i idx, __m512i v) noexcept { return _mm512_mask_permutexvar_epi64(src, k, idx, v); }

    static __m512i permutex2var(__m512i a, __m512i idx, __m512i b) noexcept { return _mm512_permutex2var_epi64(a, idx, b); }
    static __m512i permutex2var(MaskT k, __m512i a, __m512i idx, __m512i b) noexcept { return _mm512_maskz_permutex2var_epi64(k, a, idx, b); }
    static __m512i permutex2var(__m512i a, MaskT k, __m512i idx, __m512i b) noexcept { return _mm512_mask_permutex2var_epi64(a, k, idx, b); }

};

template <>
struct Avx512Ops<4>
{
    using RawT = uint32_t;
    using MaskT = __mmask16;
    static constexpr uint32_t LANES = 16;

    static __m512i zero() noexcept { return _mm512_setzero_si512(); }
    static __m512i all_ones() noexcept { return _mm512_set1_epi32(-1); }
    static __m512i iota() noexcept
    {
        return set([](auto i) noexcept { return i; });
    }

    template <typename Fn>
        requires std::invocable<Fn, uint32_t>
    static __m512i set(Fn &&fn) noexcept
    {
        return [&]<size_t... Is>(std::index_sequence<Is...>) noexcept
        {
            return _mm512_set_epi32(static_cast<uint32_t>(fn(static_cast<uint32_t>(15 - Is)))...);
        }(std::make_index_sequence<16>{});
    }

    template <std::convertible_to<uint32_t> T>
    static __m512i set(const std::array<T, 16> &arr) noexcept
    {
        return set([&](uint32_t i) noexcept { return arr.data()[i]; });
    }

    template <std::convertible_to<uint32_t>... Ts>
        requires (sizeof...(Ts) == 16)
    static __m512i set(Ts... e) noexcept
    {
        return set(std::array{static_cast<uint32_t>(e)...});
    }

    static __m512i set(uint32_t v) noexcept { return _mm512_set1_epi32(v); }
    static __m512i set(MaskT k, uint32_t v) noexcept { return _mm512_maskz_set1_epi32(k, v); }
    static __m512i set(__m512i src, MaskT k, uint32_t v) noexcept { return _mm512_mask_set1_epi32(src, k, v); }
    static __m512i set(__m512i src, MaskT k, __m512i vbcast) noexcept  { return blend(k, src, vbcast); }

    static __m512i add(__m512i a, __m512i b) noexcept { return _mm512_add_epi32(a, b); }
    static __m512i add(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_add_epi32(k, a, b); }
    static __m512i add(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_add_epi32(src, k, a, b); }

    static __m512i sub(__m512i a, __m512i b) noexcept { return _mm512_sub_epi32(a, b); }
    static __m512i sub(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_sub_epi32(k, a, b); }
    static __m512i sub(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_sub_epi32(src, k, a, b); }

    static __m512i mullo(__m512i a, __m512i b) noexcept { return _mm512_mullo_epi32(a, b); }
    static __m512i mullo(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_mullo_epi32(src, k, a, b); }
    static __m512i mullo(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_mullo_epi32(k, a, b); }

    static __m512i cvtepu8(__m512i vbytes) noexcept { return _mm512_cvtepu8_epi32(_mm512_castsi512_si128(vbytes)); }
    static __m512i cvtepu8(MaskT k, __m512i vbytes) noexcept { return _mm512_maskz_cvtepu8_epi32(k, _mm512_castsi512_si128(vbytes)); }

    static __m512i min(__m512i a, __m512i b) noexcept { return _mm512_min_epu32(a, b); }
    static __m512i min(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_min_epu32(k, a, b); }
    static __m512i min(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_min_epu32(src, k, a, b); }

    static __m512i max(__m512i a, __m512i b) noexcept { return _mm512_max_epu32(a, b); }
    static __m512i max(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_max_epu32(k, a, b); }
    static __m512i max(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_max_epu32(src, k, a, b); }

    static __m512i bit_and(__m512i a, __m512i b) noexcept { return _mm512_and_si512(a, b); }
    static __m512i bit_and(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_and_epi32(k, a, b); }
    static __m512i bit_and(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_and_epi32(src, k, a, b); }

    static __m512i bit_or(__m512i a, __m512i b) noexcept { return _mm512_or_si512(a, b); }
    static __m512i bit_or(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_or_epi32(k, a, b); }
    static __m512i bit_or(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_or_epi32(src, k, a, b); }

    static __m512i bit_xor(__m512i a, __m512i b) noexcept { return _mm512_xor_si512(a, b); }
    static __m512i bit_xor(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_xor_epi32(k, a, b); }
    static __m512i bit_xor(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_xor_epi32(src, k, a, b); }

    static __m512i sllv(__m512i v, __m512i cnt) noexcept { return _mm512_sllv_epi32(v, cnt); }
    static __m512i sllv(MaskT k, __m512i v, __m512i cnt) noexcept { return _mm512_maskz_sllv_epi32(k, v, cnt); }
    static __m512i sllv(__m512i src, MaskT k, __m512i v, __m512i cnt) noexcept { return _mm512_mask_sllv_epi32(src, k, v, cnt); }

    static __m512i srlv(__m512i v, __m512i cnt) noexcept { return _mm512_srlv_epi32(v, cnt); }
    static __m512i srlv(MaskT k, __m512i v, __m512i cnt) noexcept { return _mm512_maskz_srlv_epi32(k, v, cnt); }
    static __m512i srlv(__m512i src, MaskT k, __m512i v, __m512i cnt) noexcept { return _mm512_mask_srlv_epi32(src, k, v, cnt); }

    static __m512i slli(__m512i v, unsigned int imm) noexcept { return _mm512_slli_epi32(v, imm); }
    static __m512i slli(MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_maskz_slli_epi32(k, v, imm); }
    static __m512i slli(__m512i src, MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_mask_slli_epi32(src, k, v, imm); }

    static __m512i srli(__m512i v, unsigned int imm) noexcept { return _mm512_srli_epi32(v, imm); }
    static __m512i srli(MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_maskz_srli_epi32(k, v, imm); }
    static __m512i srli(__m512i src, MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_mask_srli_epi32(src, k, v, imm); }

    static MaskT cmpeq(__m512i a, __m512i b) noexcept { return _mm512_cmpeq_epu32_mask(a, b); }
    static MaskT cmpeq(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpeq_epu32_mask(k, a, b); }

    static MaskT cmpne(__m512i a, __m512i b) noexcept { return _mm512_cmpneq_epu32_mask(a, b); }
    static MaskT cmpne(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpneq_epu32_mask(k, a, b); }

    static MaskT cmple(__m512i a, __m512i b) noexcept { return _mm512_cmple_epu32_mask(a, b); }
    static MaskT cmple(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmple_epu32_mask(k, a, b); }

    static MaskT cmpge(__m512i a, __m512i b) noexcept { return _mm512_cmpge_epu32_mask(a, b); }
    static MaskT cmpge(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpge_epu32_mask(k, a, b); }

    static MaskT cmplt(__m512i a, __m512i b) noexcept { return _mm512_cmplt_epu32_mask(a, b); }
    static MaskT cmplt(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmplt_epu32_mask(k, a, b); }
    
    static MaskT cmpgt(__m512i a, __m512i b) noexcept { return _mm512_cmpgt_epu32_mask(a, b); }
    static MaskT cmpgt(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpgt_epu32_mask(k, a, b); }

    static __m512i blend(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_blend_epi32(k, a, b); }

    static uint32_t lane0(__m512i v) noexcept { return _mm512_cvtsi512_si32(v); }

    static uint32_t get_lane(__m512i v, uint32_t lane) noexcept { return lane0(_mm512_permutexvar_epi32(_mm512_castsi128_si512(_mm_cvtsi32_si128(lane)), v));}

    static __m512i set_lane(__m512i v, uint32_t lane, uint32_t val) noexcept { return set(v, _cvtu32_mask16(1U << lane), val); }
    static __m512i set_lane(__m512i v, uint32_t lane, __m512i vbcast) noexcept { return blend(_cvtu32_mask16(1U << lane), v, vbcast); }

    static __m512i alignr_right(__m512i cur, __m512i prev, auto n = std::cw<1>) noexcept { return _mm512_alignr_epi32(cur, prev, 16 - n); }
    static __m512i alignr_right(__m512i cur, MaskT k, __m512i prev, auto n = std::cw<1>) noexcept { return _mm512_mask_alignr_epi32(cur, k, cur, prev, 16 - n); }

    static __m512i alignr_right1(__m512i cur, __m512i prev) noexcept { return alignr_right(cur, prev, std::cw<1>); }
    static __m512i alignr_right1(__m512i cur, MaskT k, __m512i prev) noexcept { return alignr_right(cur, k, prev, std::cw<1>); }

    static __m512i alignr_left(__m512i cur, __m512i next, auto n = std::cw<1>) noexcept { return _mm512_alignr_epi32(next, cur, n); }
    static __m512i alignr_left(__m512i cur, MaskT k, __m512i next, auto n = std::cw<1>) noexcept { return _mm512_mask_alignr_epi32(cur, k, next, cur, n); }

    static __m512i alignr_left1(__m512i cur, __m512i next) noexcept { return alignr_left(cur, next, std::cw<1>); }
    static __m512i alignr_left1(__m512i cur, MaskT k, __m512i next) noexcept { return alignr_left(cur, k, next, std::cw<1>); }

    static __m512i compress(MaskT k, __m512i v) noexcept { return _mm512_maskz_compress_epi32(k, v); }
    static __m512i compress(__m512i src, MaskT k, __m512i v) noexcept { return _mm512_mask_compress_epi32(src, k, v); }

    static __m512i expand(MaskT k, __m512i v) noexcept { return _mm512_maskz_expand_epi32(k, v); }
    static __m512i expand(__m512i src, MaskT k, __m512i v) noexcept { return _mm512_mask_expand_epi32(src, k, v); }

    static __m512i load(const void *addr) noexcept { return _mm512_load_si512(addr); }
    static __m512i load(MaskT k, const void *addr) noexcept { return _mm512_maskz_load_epi32(k, addr); }
    static __m512i load(__m512i src, MaskT k, const void *addr) noexcept { return _mm512_mask_load_epi32(src, k, addr); }

    static __m512i loadu(const void *addr) noexcept { return _mm512_loadu_si512(addr); }
    static __m512i loadu(MaskT k, const void *addr) noexcept { return _mm512_maskz_loadu_epi32(k, addr); }
    static __m512i loadu(__m512i src, MaskT k, const void *addr) noexcept { return _mm512_mask_loadu_epi32(src, k, addr); }

    static void store(void *addr, __m512i v) noexcept { _mm512_store_si512(addr, v); }
    static void store(void *addr, MaskT k, __m512i v) noexcept { _mm512_mask_store_epi32(addr, k, v); }

    static void storeu(void *addr, __m512i v) noexcept { _mm512_storeu_si512(addr, v); }
    static void storeu(void *addr, MaskT k, __m512i v) noexcept { _mm512_mask_storeu_epi32(addr, k, v); }

    template <int SCALE = 4>
    static __m512i gather(MaskT k, __m512i vidx32, const void *base) noexcept
    {
        return _mm512_mask_i32gather_epi32(zero(), k, vidx32, base, SCALE);
    }

    template <int SCALE = 4>
    static __m512i gather(__m512i src, MaskT k, __m512i vidx32, const void *base) noexcept
    {
        return _mm512_mask_i32gather_epi32(src, k, vidx32, base, SCALE);
    }

    static void scatter(void *base, MaskT k, __m512i vidx32, __m512i vdata) noexcept
    {
        _mm512_mask_i32scatter_epi32(base, k, vidx32, vdata, 4);
    }

    static void expand(void *base, MaskT k, __m512i vidx, __m512i vdata) noexcept
    {
        scatter(base, k, vidx, vdata);
    }

    static uint32_t reduce_add(__m512i v) noexcept { return _mm512_reduce_add_epi32(v); }
    static uint32_t reduce_add(MaskT k, __m512i v) noexcept { return _mm512_mask_reduce_add_epi32(k, v); }

    static uint32_t reduce_or(__m512i v) noexcept { return _mm512_reduce_or_epi32(v); }
    static uint32_t reduce_or(MaskT k, __m512i v) noexcept { return _mm512_mask_reduce_or_epi32(k, v); }

    static uint32_t reduce_min(__m512i v) noexcept { return _mm512_reduce_min_epu32(v); }
    static uint32_t reduce_min(MaskT k, __m512i v) noexcept { return _mm512_mask_reduce_min_epu32(k, v); }
    static __m512i vreduce_min(__m512i v) noexcept
    {
        __m256i m256  = _mm256_min_epu32(_mm512_castsi512_si256(v), _mm512_extracti32x8_epi32(v, 1));
        __m128i m128  = _mm_min_epu32(_mm256_castsi256_si128(m256), _mm256_extracti32x4_epi32(m256, 1));
        m128          = _mm_min_epu32(m128, _mm_bsrli_si128(m128, 8));
        m128          = _mm_min_epu32(m128, _mm_bsrli_si128(m128, 4));
        return _mm512_broadcastd_epi32(m128);
    }

    static uint32_t reduce_max(__m512i v) noexcept { return _mm512_reduce_max_epu32(v); }
    static uint32_t reduce_max(MaskT k, __m512i v) noexcept { return _mm512_mask_reduce_max_epu32(k, v); }
    static __m512i vreduce_max(__m512i v) noexcept
    {
        __m256i m256  = _mm256_max_epu32(_mm512_castsi512_si256(v), _mm512_extracti32x8_epi32(v, 1));
        __m128i m128  = _mm_max_epu32(_mm256_castsi256_si128(m256), _mm256_extracti32x4_epi32(m256, 1));
        m128          = _mm_max_epu32(m128, _mm_bsrli_si128(m128, 8));
        m128          = _mm_max_epu32(m128, _mm_bsrli_si128(m128, 4));
        return _mm512_broadcastd_epi32(m128);
    }
    
    static __m512i permutexvar(__m512i idx, __m512i v) noexcept { return _mm512_permutexvar_epi32(idx, v); }
    static __m512i permutexvar(MaskT k, __m512i idx, __m512i v) noexcept { return _mm512_maskz_permutexvar_epi32(k, idx, v); }
    static __m512i permutexvar(__m512i src, MaskT k, __m512i idx, __m512i v) noexcept { return _mm512_mask_permutexvar_epi32(src, k, idx, v); }

    static __m512i permutex2var(__m512i a, __m512i idx, __m512i b) noexcept { return _mm512_permutex2var_epi32(a, idx, b); }
    static __m512i permutex2var(MaskT k, __m512i a, __m512i idx, __m512i b) noexcept { return _mm512_maskz_permutex2var_epi32(k, a, idx, b); }
    static __m512i permutex2var(__m512i a, MaskT k, __m512i idx, __m512i b) noexcept { return _mm512_mask_permutex2var_epi32(a, k, idx, b); }

};

template <>
struct Avx512Ops<2>
{
    using RawT = uint16_t;
    using MaskT = __mmask32;
    static constexpr uint32_t LANES = 32;

    static constexpr auto ALIGNR_R1_IDX = []() consteval
    {
        std::array<uint16_t, 32> a{};
        a[0] = 63;
        for (uint16_t i = 1; i < 32; ++i) a[i] = i - 1;
        return a;
    }();

    static constexpr auto ALIGNR_L1_IDX = []() consteval
    {
        std::array<uint16_t, 32> a{};
        for (uint16_t i = 0; i < 32; ++i) a[i] = i + 1;
        return a;
    }();

    static __m512i zero() noexcept { return _mm512_setzero_si512(); }
    static __m512i all_ones() noexcept { return _mm512_set1_epi16(-1); }
    static __m512i iota() noexcept
    {
        return set([](auto i) noexcept { return i; });
    }

    template <typename Fn>
        requires std::invocable<Fn, uint16_t>
    static __m512i set(Fn &&fn) noexcept
    {
        return [&]<size_t... Is>(std::index_sequence<Is...>) noexcept
        {
            return _mm512_set_epi16(static_cast<uint16_t>(fn(static_cast<uint32_t>(31 - Is)))...);
        }(std::make_index_sequence<32>{});
    }

    template <std::convertible_to<uint16_t> T>
    static __m512i set(const std::array<T, 32> &arr) noexcept
    {
        return set([&](auto i) noexcept { return arr.data()[i]; });
    }

    template <std::convertible_to<uint16_t>... Ts>
        requires (sizeof...(Ts) == 32)
    static __m512i set(Ts... e) noexcept
    {
        return set(std::array{static_cast<uint16_t>(e)...});
    }

    static __m512i set(uint16_t v) noexcept { return _mm512_set1_epi16(v); }
    static __m512i set(MaskT k, uint16_t v) noexcept { return _mm512_maskz_set1_epi16(k, v); }
    static __m512i set(__m512i src, MaskT k, uint16_t v) noexcept { return _mm512_mask_set1_epi16(src, k, v); }

    static __m512i add(__m512i a, __m512i b) noexcept { return _mm512_add_epi16(a, b); }
    static __m512i add(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_add_epi16(k, a, b); }
    static __m512i add(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_add_epi16(src, k, a, b); }

    static __m512i sub(__m512i a, __m512i b) noexcept { return _mm512_sub_epi16(a, b); }
    static __m512i sub(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_sub_epi16(k, a, b); }
    static __m512i sub(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_sub_epi16(src, k, a, b); }

    static __m512i mullo(__m512i a, __m512i b) noexcept { return _mm512_mullo_epi16(a, b); }
    static __m512i mullo(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_mullo_epi16(k, a, b); }
    static __m512i mullo(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_mullo_epi16(src, k, a, b); }

    static __m512i min(__m512i a, __m512i b) noexcept { return _mm512_min_epu16(a, b); }
    static __m512i min(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_min_epu16(k, a, b); }
    static __m512i min(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_min_epu16(src, k, a, b); }

    static __m512i max(__m512i a, __m512i b) noexcept { return _mm512_max_epu16(a, b); }
    static __m512i max(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_max_epu16(k, a, b); }
    static __m512i max(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_max_epu16(src, k, a, b); }

    static __m512i bit_and(__m512i a, __m512i b) noexcept { return _mm512_and_si512(a, b); }
    static __m512i bit_or(__m512i a, __m512i b) noexcept { return _mm512_or_si512(a, b); }
    static __m512i bit_xor(__m512i a, __m512i b) noexcept { return _mm512_xor_si512(a, b); }

    static __m512i sllv(__m512i v, __m512i cnt) noexcept { return _mm512_sllv_epi16(v, cnt); }
    static __m512i sllv(MaskT k, __m512i v, __m512i cnt) noexcept { return _mm512_maskz_sllv_epi16(k, v, cnt); }
    static __m512i sllv(__m512i src, MaskT k, __m512i v, __m512i cnt) noexcept { return _mm512_mask_sllv_epi16(src, k, v, cnt); }

    static __m512i srlv(__m512i v, __m512i cnt) noexcept { return _mm512_srlv_epi16(v, cnt); }
    static __m512i srlv(MaskT k, __m512i v, __m512i cnt) noexcept { return _mm512_maskz_srlv_epi16(k, v, cnt); }
    static __m512i srlv(__m512i src, MaskT k, __m512i v, __m512i cnt) noexcept { return _mm512_mask_srlv_epi16(src, k, v, cnt); }

    static __m512i slli(__m512i v, unsigned int imm) noexcept { return _mm512_slli_epi16(v, imm); }
    static __m512i slli(MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_maskz_slli_epi16(k, v, imm); }
    static __m512i slli(__m512i src, MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_mask_slli_epi16(src, k, v, imm); }

    static __m512i srli(__m512i v, unsigned int imm) noexcept { return _mm512_srli_epi16(v, imm); }
    static __m512i srli(MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_maskz_srli_epi16(k, v, imm); }
    static __m512i srli(__m512i src, MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_mask_srli_epi16(src, k, v, imm); }

    static MaskT cmpeq(__m512i a, __m512i b) noexcept { return _mm512_cmpeq_epu16_mask(a, b); }
    static MaskT cmpeq(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpeq_epu16_mask(k, a, b); }

    static MaskT cmpne(__m512i a, __m512i b) noexcept { return _mm512_cmpneq_epu16_mask(a, b); }
    static MaskT cmpne(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpneq_epu16_mask(k, a, b); }

    static MaskT cmple(__m512i a, __m512i b) noexcept { return _mm512_cmple_epu16_mask(a, b); }
    static MaskT cmple(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmple_epu16_mask(k, a, b); }

    static MaskT cmpge(__m512i a, __m512i b) noexcept { return _mm512_cmpge_epu16_mask(a, b); }
    static MaskT cmpge(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpge_epu16_mask(k, a, b); }

    static MaskT cmplt(__m512i a, __m512i b) noexcept { return _mm512_cmplt_epu16_mask(a, b); }
    static MaskT cmplt(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmplt_epu16_mask(k, a, b); }

    static MaskT cmpgt(__m512i a, __m512i b) noexcept { return _mm512_cmpgt_epu16_mask(a, b); }
    static MaskT cmpgt(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpgt_epu16_mask(k, a, b); }

    static __m512i blend(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_blend_epi16(k, a, b); }

    static uint16_t lane0(__m512i v) noexcept { return static_cast<uint16_t>(_mm512_cvtsi512_si32(v)); }

    static uint16_t get_lane(__m512i v, uint32_t lane) noexcept { return lane0(compress(_cvtu32_mask32(1U << lane), v)); }

    static __m512i set_lane(__m512i v, uint32_t lane, uint16_t val) noexcept { return set(v, _cvtu32_mask32(1U << lane), val); }
    
    static __m512i alignr_right1(__m512i cur, __m512i prev) noexcept
    {
        return _mm512_permutex2var_epi16(cur, set(ALIGNR_R1_IDX), prev);
    }

    static __m512i alignr_right1(__m512i cur, MaskT k, __m512i prev) noexcept
    {
        return _mm512_mask_permutex2var_epi16(cur, k, set(ALIGNR_R1_IDX), prev);
    }

    static __m512i alignr_left1(__m512i cur, __m512i next) noexcept
    {
        return _mm512_permutex2var_epi16(cur, set(ALIGNR_L1_IDX), next);
    }

    static __m512i alignr_left1(__m512i cur, MaskT k, __m512i next) noexcept
    {
        return _mm512_mask_permutex2var_epi16(cur, k, set(ALIGNR_L1_IDX), next);
    }

    static __m512i compress(MaskT k, __m512i v) noexcept { return _mm512_maskz_compress_epi16(k, v); }
    static __m512i compress(__m512i src, MaskT k, __m512i v) noexcept { return _mm512_mask_compress_epi16(src, k, v); }

    static __m512i expand(MaskT k, __m512i v) noexcept { return _mm512_maskz_expand_epi16(k, v); }
    static __m512i expand(__m512i src, MaskT k, __m512i v) noexcept { return _mm512_mask_expand_epi16(src, k, v); }

    static __m512i load(const void *addr) noexcept { return _mm512_load_si512(addr); }
    static __m512i load(MaskT k, const void *addr) noexcept { return _mm512_maskz_loadu_epi16(k, addr); }
    static __m512i load(__m512i src, MaskT k, const void *addr) noexcept { return _mm512_mask_loadu_epi16(src, k, addr); }

    static __m512i loadu(const void *addr) noexcept { return _mm512_loadu_si512(addr); }
    static __m512i loadu(MaskT k, const void *addr) noexcept { return _mm512_maskz_loadu_epi16(k, addr); }
    static __m512i loadu(__m512i src, MaskT k, const void *addr) noexcept { return _mm512_mask_loadu_epi16(src, k, addr); }

    static void store(void *addr, __m512i v) noexcept { _mm512_store_si512(addr, v); }
    static void store(void *addr, MaskT k, __m512i v) noexcept { _mm512_mask_storeu_epi16(addr, k, v); }

    static void storeu(void *addr, __m512i v) noexcept { _mm512_storeu_si512(addr, v); }
    static void storeu(void *addr, MaskT k, __m512i v) noexcept { _mm512_mask_storeu_epi16(addr, k, v); }

    template <int SCALE = 2>
    static __m512i gather(__m512i src, MaskT k, __m512i vidx32, const void *base) noexcept
    {
        __mmask16 k16 = static_cast<__mmask16>(k);
        __m512i v32 = [&]() noexcept -> __m512i 
        {
            if constexpr (SCALE == 1 || SCALE == 2 || SCALE == 4 || SCALE == 8)
                return _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), k16, vidx32, base, SCALE);
            else
                return _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), k16, _mm512_mullo_epi32(vidx32, _mm512_set1_epi32(SCALE)), base, 1);
        }();
        return _mm512_mask_mov_epi16(src, k, _mm512_castsi256_si512(_mm512_cvtepi32_epi16(v32)));
    }

    template <int SCALE = 2>
    static __m512i gather(MaskT k, __m512i vidx32, const void *base) noexcept
    {
        __mmask16 k16 = static_cast<__mmask16>(k);
        __m512i v32 = [&]() noexcept -> __m512i 
        {
            if constexpr (SCALE == 1 || SCALE == 2 || SCALE == 4 || SCALE == 8)
                return _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), k16, vidx32, base, SCALE);
            else
                return _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), k16, _mm512_mullo_epi32(vidx32, _mm512_set1_epi32(SCALE)), base, 1);
        }();
        return _mm512_zextsi256_si512(_mm512_cvtepi32_epi16(v32));
    }

    static void expand(void *base, MaskT k, __m512i vidx, __m512i vdata) noexcept
    {
        uint16_t m     = static_cast<uint16_t>(k);
        __m512i ones   = _mm512_set1_epi64(1);
        __m512i vlo    = _mm512_maskz_sllv_epi64(static_cast<__mmask8>(m), ones, _mm512_cvtepu32_epi64(_mm512_castsi512_si256(vidx)));
        __m512i vhi    = _mm512_maskz_sllv_epi64(static_cast<__mmask8>(m >> 8), ones, _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(vidx, 1)));
        uint64_t sbits = static_cast<uint64_t>(_mm512_reduce_or_epi64(_mm512_or_si512(vlo, vhi)));

        auto *dst        = static_cast<__m512i *>(base);
        uint32_t lo_mask = static_cast<uint32_t>(sbits);
        uint32_t hi_mask = static_cast<uint32_t>(sbits >> 32);
        if (lo_mask != 0)
            _mm512_store_si512(&dst[0], _mm512_mask_expand_epi16(_mm512_load_si512(&dst[0]), lo_mask, vdata));
        if (hi_mask != 0)
        {
            uint32_t lo_cnt  = static_cast<uint32_t>(std::popcount(lo_mask));
            __m512i vdata_hi = _mm512_maskz_compress_epi16(static_cast<__mmask32>(UINT64_MAX << lo_cnt), vdata);

            _mm512_store_si512(&dst[1], _mm512_mask_expand_epi16(_mm512_load_si512(&dst[1]), hi_mask, vdata_hi));
        }
    }

    static void scatter(void *base, MaskT k, __m512i vidx, __m512i vdata) noexcept
    {
        uint16_t rem         = static_cast<uint16_t>(k);
        auto *dst            = static_cast<__m512i *>(base);
        const __m512i vlanes = _mm512_set1_epi32(32);
        const __m512i ones   = _mm512_set1_epi64(1);
        __m512i vrel         = vidx;

        alignas(64) uint32_t tmp[32];

        for (size_t b = 0uz; rem != 0; ++b, vrel = _mm512_sub_epi32(vrel, vlanes))
        {
            __mmask16 in_blk = _mm512_mask_cmplt_epu32_mask(rem, vrel, vlanes);
            if (in_blk == 0)
                continue;

            rem &= static_cast<uint16_t>(~in_blk);

            __m512i sub_data = _mm512_maskz_compress_epi16(static_cast<__mmask32>(in_blk), vdata);
            __m512i sub_rel  = _mm512_maskz_compress_epi32(in_blk, vrel);
            __m512i vdata32  = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(sub_data));

            uint16_t cm    = static_cast<uint16_t>(_bzhi_u32(UINT32_MAX, std::popcount(in_blk)));
            __m512i vlo    = _mm512_maskz_sllv_epi64(static_cast<__mmask8>(cm), ones, _mm512_cvtepu32_epi64(_mm512_castsi512_si256(sub_rel)));
            __m512i vhi    = _mm512_maskz_sllv_epi64(static_cast<__mmask8>(cm >> 8), ones, _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(sub_rel, 1)));
            uint32_t dmask = static_cast<uint32_t>(_mm512_reduce_or_epi64(_mm512_or_si512(vlo, vhi)));

            _mm512_mask_i32scatter_epi32(tmp, cm, sub_rel, vdata32, 4);

            __m256i p0   = _mm512_cvtepi32_epi16(_mm512_load_si512(&tmp[0]));
            __m256i p1   = _mm512_cvtepi32_epi16(_mm512_load_si512(&tmp[16]));
            __m512i perm = _mm512_inserti64x4(_mm512_castsi256_si512(p0), p1, 1);

            _mm512_store_si512(&dst[b], _mm512_mask_blend_epi16(dmask, _mm512_load_si512(&dst[b]), perm));
        }
    }

    static __m512i vreduce_min(__m512i v) noexcept
    {
        __m256i m256 = _mm256_min_epu16(_mm512_castsi512_si256(v), _mm512_extracti32x8_epi32(v, 1));
        __m128i m128 = _mm_min_epu16(_mm256_castsi256_si128(m256), _mm256_extracti32x4_epi32(m256, 1));
        m128         = _mm_min_epu16(m128, _mm_bsrli_si128(m128, 8));
        m128         = _mm_min_epu16(m128, _mm_bsrli_si128(m128, 4));
        m128         = _mm_min_epu16(m128, _mm_bsrli_si128(m128, 2));
        return _mm512_broadcastw_epi16(m128);
    }

    static __m512i vreduce_max(__m512i v) noexcept
    {
        __m256i m256 = _mm256_max_epu16(_mm512_castsi512_si256(v), _mm512_extracti32x8_epi32(v, 1));
        __m128i m128 = _mm_max_epu16(_mm256_castsi256_si128(m256), _mm256_extracti32x4_epi32(m256, 1));
        m128         = _mm_max_epu16(m128, _mm_bsrli_si128(m128, 8));
        m128         = _mm_max_epu16(m128, _mm_bsrli_si128(m128, 4));
        m128         = _mm_max_epu16(m128, _mm_bsrli_si128(m128, 2));
        return _mm512_broadcastw_epi16(m128);
    }

    static __m512i cvtepu8(__m512i vbytes) noexcept { return _mm512_cvtepu8_epi16(_mm512_castsi512_si256(vbytes)); }
    static __m512i cvtepu8(MaskT k, __m512i vbytes) noexcept { return _mm512_maskz_cvtepu8_epi16(k, _mm512_castsi512_si256(vbytes)); }
    static __m512i cvtepu8(__m512i src, MaskT k, __m512i vbytes) noexcept { return _mm512_mask_cvtepu8_epi16(src, k, _mm512_castsi512_si256(vbytes)); }

    static __m512i permutexvar(__m512i idx, __m512i v) noexcept { return _mm512_permutexvar_epi16(idx, v); }
    static __m512i permutexvar(MaskT k, __m512i idx, __m512i v) noexcept { return _mm512_maskz_permutexvar_epi16(k, idx, v); }
    static __m512i permutexvar(__m512i src, MaskT k, __m512i idx, __m512i v) noexcept { return _mm512_mask_permutexvar_epi16(src, k, idx, v); }

    static __m512i permutex2var(__m512i a, __m512i idx, __m512i b) noexcept { return _mm512_permutex2var_epi16(a, idx, b); }
    static __m512i permutex2var(MaskT k, __m512i a, __m512i idx, __m512i b) noexcept { return _mm512_maskz_permutex2var_epi16(k, a, idx, b); }
    static __m512i permutex2var(__m512i a, MaskT k, __m512i idx, __m512i b) noexcept { return _mm512_mask_permutex2var_epi16(a, k, idx, b); }


};


template <>
struct Avx512Ops<1>
{
    using RawT = uint8_t;
    using MaskT = __mmask64;
    static constexpr uint32_t LANES = 64;

    static constexpr auto ALIGNR_R1_IDX = []() consteval
    {
        std::array<uint8_t, 64> a{};
        a[0] = 127;
        for (uint8_t i = 1; i < 64; ++i) a[i] = i - 1;
        return a;
    }();

    static constexpr auto ALIGNR_L1_IDX = []() consteval
    {
        std::array<uint8_t, 64> a{};
        for (uint8_t i = 0; i < 64; ++i) a[i] = i + 1;
        return a;
    }();

    
    static __m512i zero() noexcept { return _mm512_setzero_si512(); }
    static __m512i all_ones() noexcept { return _mm512_set1_epi8(-1); }
    static __m512i iota() noexcept
    {
        return set([](auto i) noexcept { return i; });
    }

    template <typename Fn>
        requires std::invocable<Fn, uint8_t>
    static __m512i set(Fn &&fn) noexcept
    {
        return [&]<size_t... Is>(std::index_sequence<Is...>) noexcept
        {
            return _mm512_set_epi8(static_cast<uint8_t>(fn(static_cast<uint32_t>(63 - Is)))...);
        }(std::make_index_sequence<64>{});
    }

    template <std::convertible_to<uint8_t> T>
    static __m512i set(const std::array<T, 64> &arr) noexcept
    {
        return set([&](auto i) noexcept { return arr.data()[i]; });
    }

    template <std::convertible_to<uint8_t>... Ts>
        requires (sizeof...(Ts) == 64)
    static __m512i set(Ts... e) noexcept
    {
        return set(std::array{static_cast<uint8_t>(e)...});
    }


    static __m512i set(uint8_t v) noexcept { return _mm512_set1_epi8(v); }
    static __m512i set(MaskT k, uint8_t v) noexcept { return _mm512_maskz_set1_epi8(k, v); }
    static __m512i set(__m512i src, MaskT k, uint8_t v) noexcept { return _mm512_mask_set1_epi8(src, k, v); }

    static __m512i add(__m512i a, __m512i b) noexcept { return _mm512_add_epi8(a, b); }
    static __m512i add(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_add_epi8(k, a, b); }
    static __m512i add(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_add_epi8(src, k, a, b); }

    static __m512i sub(__m512i a, __m512i b) noexcept { return _mm512_sub_epi8(a, b); }
    static __m512i sub(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_sub_epi8(k, a, b); }
    static __m512i sub(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_sub_epi8(src, k, a, b); }

    static __m512i min(__m512i a, __m512i b) noexcept { return _mm512_min_epu8(a, b); }
    static __m512i min(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_min_epu8(k, a, b); }
    static __m512i min(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_min_epu8(src, k, a, b); }

    static __m512i max(__m512i a, __m512i b) noexcept { return _mm512_max_epu8(a, b); }
    static __m512i max(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_maskz_max_epu8(k, a, b); }
    static __m512i max(__m512i src, MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_max_epu8(src, k, a, b); }

    static __m512i bit_and(__m512i a, __m512i b) noexcept { return _mm512_and_si512(a, b); }
    static __m512i bit_or(__m512i a, __m512i b) noexcept { return _mm512_or_si512(a, b); }
    static __m512i bit_xor(__m512i a, __m512i b) noexcept { return _mm512_xor_si512(a, b); }

    static __m512i slli(__m512i v, unsigned int imm) noexcept { return _mm512_slli_epi16(v, imm); }
    static __m512i slli(MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_maskz_slli_epi16(k, v, imm); }
    static __m512i slli(__m512i src, MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_mask_slli_epi16(src, k, v, imm); }

    static __m512i srli(__m512i v, unsigned int imm) noexcept { return _mm512_srli_epi16(v, imm); }
    static __m512i srli(MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_maskz_srli_epi16(k, v, imm); }
    static __m512i srli(__m512i src, MaskT k, __m512i v, unsigned int imm) noexcept { return _mm512_mask_srli_epi16(src, k, v, imm); }

    static MaskT cmpeq(__m512i a, __m512i b) noexcept { return _mm512_cmpeq_epu8_mask(a, b); }
    static MaskT cmpeq(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpeq_epu8_mask(k, a, b); }

    static MaskT cmpne(__m512i a, __m512i b) noexcept { return _mm512_cmpneq_epu8_mask(a, b); }
    static MaskT cmpne(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpneq_epu8_mask(k, a, b); }

    static MaskT cmple(__m512i a, __m512i b) noexcept { return _mm512_cmple_epu8_mask(a, b); }
    static MaskT cmple(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmple_epu8_mask(k, a, b); }

    static MaskT cmpge(__m512i a, __m512i b) noexcept { return _mm512_cmpge_epu8_mask(a, b); }
    static MaskT cmpge(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpge_epu8_mask(k, a, b); }

    static MaskT cmplt(__m512i a, __m512i b) noexcept { return _mm512_cmplt_epu8_mask(a, b); }
    static MaskT cmplt(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmplt_epu8_mask(k, a, b); }

    static MaskT cmpgt(__m512i a, __m512i b) noexcept { return _mm512_cmpgt_epu8_mask(a, b); }
    static MaskT cmpgt(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_cmpgt_epu8_mask(k, a, b); }

    static __m512i blend(MaskT k, __m512i a, __m512i b) noexcept { return _mm512_mask_blend_epi8(k, a, b); }

    static uint8_t lane0(__m512i v) noexcept { return static_cast<uint8_t>(_mm512_cvtsi512_si32(v)); }
    
    static uint8_t get_lane(__m512i v, uint32_t lane) noexcept { return lane0(compress(_cvtu64_mask64(1ULL << lane), v)); }

    static __m512i set_lane(__m512i v, uint32_t lane, uint8_t val) noexcept { return set(v, _cvtu64_mask64(1ULL << lane), val); }

    static __m512i alignr_right1(__m512i cur, __m512i prev) noexcept
    {
        return _mm512_permutex2var_epi8(cur, set(ALIGNR_R1_IDX), prev);
    }

    static __m512i alignr_right1(__m512i cur, MaskT k, __m512i prev) noexcept
    {
        return _mm512_mask_permutex2var_epi8(cur, k, set(ALIGNR_R1_IDX), prev);
    }

    static __m512i alignr_left1(__m512i cur, __m512i next) noexcept
    {
        return _mm512_permutex2var_epi8(cur, set(ALIGNR_L1_IDX), next);
    }

    static __m512i alignr_left1(__m512i cur, MaskT k, __m512i next) noexcept
    {
        return _mm512_mask_permutex2var_epi8(cur, k, set(ALIGNR_L1_IDX), next);
    }
    
    static __m512i compress(MaskT k, __m512i v) noexcept { return _mm512_maskz_compress_epi8(k, v); }
    static __m512i compress(__m512i src, MaskT k, __m512i v) noexcept { return _mm512_mask_compress_epi8(src, k, v); }

    static __m512i expand(MaskT k, __m512i v) noexcept { return _mm512_maskz_expand_epi8(k, v); }
    static __m512i expand(__m512i src, MaskT k, __m512i v) noexcept { return _mm512_mask_expand_epi8(src, k, v); }

    static __m512i load(const void *addr) noexcept { return _mm512_load_si512(addr); }
    static __m512i load(MaskT k, const void *addr) noexcept { return _mm512_maskz_loadu_epi8(k, addr); }
    static __m512i load(__m512i src, MaskT k, const void *addr) noexcept { return _mm512_mask_loadu_epi8(src, k, addr); }

    static __m512i loadu(const void *addr) noexcept { return _mm512_loadu_si512(addr); }
    static __m512i loadu(MaskT k, const void *addr) noexcept { return _mm512_maskz_loadu_epi8(k, addr); }
    static __m512i loadu(__m512i src, MaskT k, const void *addr) noexcept { return _mm512_mask_loadu_epi8(src, k, addr); }

    static void store(void *addr, __m512i v) noexcept { _mm512_store_si512(addr, v); }
    static void store(void *addr, MaskT k, __m512i v) noexcept { _mm512_mask_storeu_epi8(addr, k, v); }

    static void storeu(void *addr, __m512i v) noexcept { _mm512_storeu_si512(addr, v); }
    static void storeu(void *addr, MaskT k, __m512i v) noexcept { _mm512_mask_storeu_epi8(addr, k, v); }

    template <int SCALE = 2>
    static __m512i gather(__m512i src, MaskT k, __m512i vidx32, const void *base) noexcept
    {
        __mmask16 k16 = static_cast<__mmask16>(k);
        __m512i v32 = [&]() noexcept -> __m512i 
        {
            if constexpr (SCALE == 1 || SCALE == 2 || SCALE == 4 || SCALE == 8)
                return _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), k16, vidx32, base, SCALE);
            else
                return _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), k16, _mm512_mullo_epi32(vidx32, _mm512_set1_epi32(SCALE)), base, 1);
        }();
        return _mm512_mask_mov_epi16(src, k, _mm512_castsi256_si512(_mm512_cvtepi32_epi16(v32)));
    }

    template <int SCALE = 2>
    static __m512i gather(MaskT k, __m512i vidx32, const void *base) noexcept
    {
        __mmask16 k16 = static_cast<__mmask16>(k);
        __m512i v32 = [&]() noexcept -> __m512i 
        {
            if constexpr (SCALE == 1 || SCALE == 2 || SCALE == 4 || SCALE == 8)
                return _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), k16, vidx32, base, SCALE);
            else
                return _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), k16, _mm512_mullo_epi32(vidx32, _mm512_set1_epi32(SCALE)), base, 1);
        }();
        return _mm512_zextsi256_si512(_mm512_cvtepi32_epi16(v32));
    }

    static void expand(void *base, MaskT k, __m512i vidx, __m512i vdata) noexcept
    {
        uint16_t m     = static_cast<uint16_t>(k);
        __m512i ones   = _mm512_set1_epi64(1);
        __m512i vlo    = _mm512_maskz_sllv_epi64(static_cast<__mmask8>(m), ones, _mm512_cvtepu32_epi64(_mm512_castsi512_si256(vidx)));
        __m512i vhi    = _mm512_maskz_sllv_epi64(static_cast<__mmask8>(m >> 8), ones, _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(vidx, 1)));
        uint64_t sbits = static_cast<uint64_t>(_mm512_reduce_or_epi64(_mm512_or_si512(vlo, vhi)));

        auto *dst = static_cast<__m512i *>(base);
        _mm512_store_si512(&dst[0], _mm512_mask_expand_epi8(_mm512_load_si512(&dst[0]), sbits, vdata));
    }

    static void scatter(void *base, MaskT k, __m512i vidx, __m512i vdata) noexcept
    {
        uint16_t rem         = static_cast<uint16_t>(k);
        auto *dst            = static_cast<__m512i *>(base);
        const __m512i vlanes = _mm512_set1_epi32(64);
        const __m512i ones   = _mm512_set1_epi64(1);
        __m512i vrel         = vidx;

        alignas(64) uint32_t tmp[64];

        for (size_t b = 0uz; rem != 0; ++b, vrel = _mm512_sub_epi32(vrel, vlanes))
        {
            __mmask16 in_blk = _mm512_mask_cmplt_epu32_mask(rem, vrel, vlanes);
            if (in_blk == 0)
                continue;

            rem &= static_cast<uint16_t>(~in_blk);

            __m512i sub_data = _mm512_maskz_compress_epi8(static_cast<__mmask64>(in_blk), vdata);
            __m512i sub_rel  = _mm512_maskz_compress_epi32(in_blk, vrel);
            __m512i vdata32  = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(sub_data));

            uint16_t cm    = static_cast<uint16_t>(_bzhi_u32(UINT32_MAX, std::popcount(in_blk)));
            __m512i vlo    = _mm512_maskz_sllv_epi64(static_cast<__mmask8>(cm), ones, _mm512_cvtepu32_epi64(_mm512_castsi512_si256(sub_rel)));
            __m512i vhi    = _mm512_maskz_sllv_epi64(static_cast<__mmask8>(cm >> 8), ones, _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(sub_rel, 1)));
            uint64_t dmask = static_cast<uint64_t>(_mm512_reduce_or_epi64(_mm512_or_si512(vlo, vhi)));

            _mm512_mask_i32scatter_epi32(tmp, cm, sub_rel, vdata32, 4);

            __m128i p0   = _mm512_cvtepi32_epi8(_mm512_load_si512(&tmp[0]));
            __m128i p1   = _mm512_cvtepi32_epi8(_mm512_load_si512(&tmp[16]));
            __m128i p2   = _mm512_cvtepi32_epi8(_mm512_load_si512(&tmp[32]));
            __m128i p3   = _mm512_cvtepi32_epi8(_mm512_load_si512(&tmp[48]));
            __m512i perm = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(
                _mm512_castsi128_si512(p0), p1, 1), p2, 2), p3, 3);

            _mm512_store_si512(&dst[b], _mm512_mask_blend_epi8(dmask, _mm512_load_si512(&dst[b]), perm));
        }
    }

    static __m512i vreduce_min(__m512i v) noexcept
    {
        __m256i m256 = _mm256_min_epu8(_mm512_castsi512_si256(v), _mm512_extracti32x8_epi32(v, 1));
        __m128i m128 = _mm_min_epu8(_mm256_castsi256_si128(m256), _mm256_extracti32x4_epi32(m256, 1));
        m128         = _mm_min_epu8(m128, _mm_bsrli_si128(m128, 8));
        m128         = _mm_min_epu8(m128, _mm_bsrli_si128(m128, 4));
        m128         = _mm_min_epu8(m128, _mm_bsrli_si128(m128, 2));
        m128         = _mm_min_epu8(m128, _mm_bsrli_si128(m128, 1));
        return _mm512_broadcastb_epi8(m128);
    }

    static __m512i vreduce_max(__m512i v) noexcept
    {
        __m256i m256 = _mm256_max_epu8(_mm512_castsi512_si256(v), _mm512_extracti32x8_epi32(v, 1));
        __m128i m128 = _mm_max_epu8(_mm256_castsi256_si128(m256), _mm256_extracti32x4_epi32(m256, 1));
        m128         = _mm_max_epu8(m128, _mm_bsrli_si128(m128, 8));
        m128         = _mm_max_epu8(m128, _mm_bsrli_si128(m128, 4));
        m128         = _mm_max_epu8(m128, _mm_bsrli_si128(m128, 2));
        m128         = _mm_max_epu8(m128, _mm_bsrli_si128(m128, 1));
        return _mm512_broadcastb_epi8(m128);
    }

    static __m512i cvtepu8(__m512i vbytes) noexcept { return vbytes; }
    static __m512i cvtepu8(MaskT k, __m512i vbytes) noexcept { return _mm512_maskz_mov_epi8(k, vbytes); }
    static __m512i cvtepu8(__m512i src, MaskT k, __m512i vbytes) noexcept { return _mm512_mask_mov_epi8(src, k, vbytes); }

    static __m512i permutexvar(__m512i idx, __m512i v) noexcept { return _mm512_permutexvar_epi8(idx, v); }
    static __m512i permutexvar(MaskT k, __m512i idx, __m512i v) noexcept { return _mm512_maskz_permutexvar_epi8(k, idx, v); }
    static __m512i permutexvar(__m512i src, MaskT k, __m512i idx, __m512i v) noexcept { return _mm512_mask_permutexvar_epi8(src, k, idx, v); }

    static __m512i permutex2var(__m512i a, __m512i idx, __m512i b) noexcept { return _mm512_permutex2var_epi8(a, idx, b); }
    static __m512i permutex2var(MaskT k, __m512i a, __m512i idx, __m512i b) noexcept { return _mm512_maskz_permutex2var_epi8(k, a, idx, b); }
    static __m512i permutex2var(__m512i a, MaskT k, __m512i idx, __m512i b) noexcept { return _mm512_mask_permutex2var_epi8(a, k, idx, b); }

};



template <typename T>
concept IndexableKey = std::is_trivially_copyable_v<T> && std::has_single_bit(sizeof(T)) && sizeof(T) <= 8;

template <IndexableKey T>
using RegTraits = Avx512Ops<sizeof(T)>;


template <IndexableKey T>
using RawKeyOf = std::tuple_element_t<
    std::countr_zero(sizeof(T)),
    std::tuple<uint8_t, uint16_t, uint32_t, uint64_t>>;


template <IndexableKey T>
inline constexpr auto to_bits(T t)
{
    return std::bit_cast<RawKeyOf<T>>(t);
}