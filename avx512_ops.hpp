#pragma once

#include <cstdint>
#include <concepts>
#include <bit>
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
    static __m512i iota() noexcept { return _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7); }
    
    template <std::convertible_to<uint64_t>... Ts>
        requires (sizeof...(Ts) == 8uz)
    static __m512i set(Ts... e) noexcept
    {
        return [&]<size_t... Is>(std::index_sequence<Is...>) noexcept
        {
            return _mm512_set_epi64(static_cast<long long>(static_cast<uint64_t>(e...[7uz - Is]))...);
        }(std::make_index_sequence<8uz>{});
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

    static __m512i alignr_right1(__m512i cur, __m512i prev) noexcept { return _mm512_alignr_epi64(cur, prev, 7); }
    static __m512i alignr_right1(__m512i cur, MaskT k, __m512i prev) noexcept { return _mm512_mask_alignr_epi64(cur, k, cur, prev, 7); }

    static __m512i alignr_left1(__m512i cur, __m512i next) noexcept { return _mm512_alignr_epi64(next, cur, 1); }
    static __m512i alignr_left1(__m512i cur, MaskT k, __m512i next) noexcept { return _mm512_mask_alignr_epi64(cur, k, next, cur, 1); }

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
    static __m512i gather_u32_idx(MaskT k, __m512i vidx32, const void *base) noexcept
    {
        return _mm512_mask_i32gather_epi64(zero(), k, _mm512_castsi512_si256(vidx32), base, SCALE);
    }

    template <int SCALE = 8>
    static __m512i gather_u32_idx(__m512i src, MaskT k, __m512i vidx32, const void *base) noexcept
    {
        return _mm512_mask_i32gather_epi64(src, k, _mm512_castsi512_si256(vidx32), base, SCALE);
    }

    template <int SCALE = 1>
    static __m512i gather_u32_to_u64(__m512i src, MaskT k, __m512i vidx32, const void *base) noexcept
    {
        __m256i g = _mm256_mmask_i32gather_epi32(_mm256_setzero_si256(), k, _mm512_castsi512_si256(vidx32), base, SCALE);
        return _mm512_mask_cvtepu32_epi64(src, k, g);
    }

    static void scatter_u32_idx(void *base, MaskT k, __m512i vidx32, __m512i vdata) noexcept
    {
        _mm512_mask_i32scatter_epi64(base, k, _mm512_castsi512_si256(vidx32), vdata, 8);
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
};

template <>
struct Avx512Ops<4>
{
    using RawT = uint32_t;
    using MaskT = __mmask16;
    static constexpr uint32_t LANES = 16;

    static __m512i zero() noexcept { return _mm512_setzero_si512(); }
    static __m512i all_ones() noexcept { return _mm512_set1_epi32(-1); }
    static __m512i iota() noexcept { return _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }

    template <std::convertible_to<uint32_t>... Ts>
        requires (sizeof...(Ts) == 16uz)
    static __m512i set(Ts... e) noexcept
    {
        return [&]<size_t... Is>(std::index_sequence<Is...>) noexcept
        {
            return _mm512_set_epi32(static_cast<int>(static_cast<uint32_t>(e...[15uz - Is]))...);
        }(std::make_index_sequence<16uz>{});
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

    static __m512i alignr_right1(__m512i cur, __m512i prev) noexcept { return _mm512_alignr_epi32(cur, prev, 15); }
    static __m512i alignr_right1(__m512i cur, MaskT k, __m512i prev) noexcept { return _mm512_mask_alignr_epi32(cur, k, cur, prev, 15); }

    static __m512i alignr_left1(__m512i cur, __m512i next) noexcept { return _mm512_alignr_epi32(next, cur, 1); }
    static __m512i alignr_left1(__m512i cur, MaskT k, __m512i next) noexcept { return _mm512_mask_alignr_epi32(cur, k, next, cur, 1); }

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
    static __m512i gather_u32_idx(MaskT k, __m512i vidx32, const void *base) noexcept
    {
        return _mm512_mask_i32gather_epi32(zero(), k, vidx32, base, SCALE);
    }

    template <int SCALE = 4>
    static __m512i gather_u32_idx(__m512i src, MaskT k, __m512i vidx32, const void *base) noexcept
    {
        return _mm512_mask_i32gather_epi32(src, k, vidx32, base, SCALE);
    }

    static void scatter_u32_idx(void *base, MaskT k, __m512i vidx32, __m512i vdata) noexcept
    {
        _mm512_mask_i32scatter_epi32(base, k, vidx32, vdata, 4);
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
};

template <>
struct Avx512Ops<2>
{
    using RawT = uint16_t;
    using MaskT = __mmask32;
    static constexpr uint32_t LANES = 32;

    static __m512i zero() noexcept { return _mm512_setzero_si512(); }
    static __m512i all_ones() noexcept { return _mm512_set1_epi16(-1); }
    static __m512i iota() noexcept
    {
        return _mm512_set_epi16(
            31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16,
            15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    }

    template <std::convertible_to<uint16_t>... Ts>
        requires (sizeof...(Ts) == 32uz)
    static __m512i set(Ts... e) noexcept
    {
        return _mm512_setr_epi16(static_cast<short>(static_cast<uint16_t>(e))...);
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
        const __m512i idx = _mm512_set_epi16(
            30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15,
            14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,  0, 63);
        return _mm512_permutex2var_epi16(cur, idx, prev);
    }

    static __m512i alignr_right1(__m512i cur, MaskT k, __m512i prev) noexcept
    {
        const __m512i idx = _mm512_set_epi16(
            30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15,
            14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,  0, 63);
        return _mm512_mask_permutex2var_epi16(cur, k, idx, prev);
    }

    static __m512i alignr_left1(__m512i cur, __m512i next) noexcept
    {
        const __m512i idx = _mm512_set_epi16(
            32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
            16, 15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1);
        return _mm512_permutex2var_epi16(cur, idx, next);
    }

    static __m512i alignr_left1(__m512i cur, MaskT k, __m512i next) noexcept
    {
        const __m512i idx = _mm512_set_epi16(
             0, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
            16, 15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1);
        return _mm512_mask_permutexvar_epi16(cur, k, idx, next);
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

};


template <>
struct Avx512Ops<1>
{
    using RawT = uint8_t;
    using MaskT = __mmask64;
    static constexpr uint32_t LANES = 64;

    static __m512i zero() noexcept { return _mm512_setzero_si512(); }
    static __m512i all_ones() noexcept { return _mm512_set1_epi8(-1); }
    static __m512i iota() noexcept
    {
        return _mm512_set_epi8(
            63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48,
            47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32,
            31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16,
            15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,  0);
    }

    template <std::convertible_to<uint8_t>... Ts>
        requires (sizeof...(Ts) == 64uz)
    static __m512i set(Ts... e) noexcept
    {
        return _mm512_setr_epi8(static_cast<char>(static_cast<uint8_t>(e))...);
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
        const __m512i idx = _mm512_set_epi8(
             62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47,
             46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31,
             30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15,
             14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,  0, 127);
        return _mm512_permutex2var_epi8(cur, idx, prev);
    }

    static __m512i alignr_right1(__m512i cur, MaskT k, __m512i prev) noexcept
    {
        const __m512i idx = _mm512_set_epi8(
            62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49, 48, 47,
            46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31,
            30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15,
            14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,  0, 127);
        return _mm512_mask_permutex2var_epi8(cur, k, idx, prev);
    }

    static __m512i alignr_left1(__m512i cur, __m512i next) noexcept
    {
        const __m512i idx = _mm512_set_epi8(
            64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49,
            48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33,
            32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
            16, 15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1);
        return _mm512_permutex2var_epi8(cur, idx, next);
    }

    static __m512i alignr_left1(__m512i cur, MaskT k, __m512i next) noexcept
    {
        const __m512i idx = _mm512_set_epi8(
             0, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49,
            48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33,
            32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
            16, 15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1);
        return _mm512_mask_permutexvar_epi8(cur, k, idx, next);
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