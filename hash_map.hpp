#pragma once

#include <optional>
#include <numeric>
#include <bit>
#include <utility>
#include <stdexcept>
#include "avx512_ops.hpp"
#include "meta_helpers.hpp"

template <typename ElemT, uint32_t GROUP_LANES>
concept SimdRegElem = IndexableKey<ElemT> && (GROUP_LANES * sizeof(ElemT) == 64);

template <uint32_t GROUP_LANES, typename ElemT, typename CarryT>
constexpr auto make_shift_carry(CarryT val) noexcept
{
    if constexpr (SimdRegElem<ElemT, GROUP_LANES> && std::same_as<CarryT, ElemT>)
        return RegTraits<ElemT>::set(to_bits(val));
    else
        return std::move(val);
}

template <
    IndexableKey KeyT,
    typename ValueT,
    uint32_t CAPACITY,
    KeyT EMPTY_KEY>
    requires (CAPACITY >= 1)
class SimdBucketHashMap
{
    using RawKey = RawKeyOf<KeyT>;
    using Tr = RegTraits<KeyT>;
    using MaskT = typename Tr::MaskT;

    static constexpr auto     RAW_EMPTY   = to_bits(EMPTY_KEY);
    static constexpr uint32_t KEY_LANES   = 64u / sizeof(RawKey);
    static constexpr uint32_t VAL_LANES   = IndexableKey<ValueT>
        ? (64u / static_cast<uint32_t>(sizeof(ValueT)))
        : KEY_LANES;
    static constexpr uint32_t BLOCK_LANES = std::max(KEY_LANES, VAL_LANES);
    static constexpr uint32_t BLOCK_REGS  = BLOCK_LANES / KEY_LANES;
    static constexpr uint32_t ACTUAL_CAP  = align_up(CAPACITY, BLOCK_LANES);
    static_assert(ACTUAL_CAP >= CAPACITY, "CAPACITY overflows uint32_t when aligned to BLOCK_LANES");
    static constexpr uint32_t NUM_GROUPS  = ACTUAL_CAP / KEY_LANES;


    alignas(64) KeyT   keys[ACTUAL_CAP];
    alignas(64) ValueT values[ACTUAL_CAP]{};
    uint32_t count = 0;

    static constexpr bool is_valid_key(KeyT key) noexcept
    {
        auto raw = to_bits(key);
        return raw != RAW_EMPTY;
    }

    static constexpr uint32_t hash_group(KeyT key) noexcept
    {
        [[assume(is_valid_key(key))]];
        if constexpr (NUM_GROUPS == 1)
            return 0;

        uint32_t h = 0;
        if constexpr (sizeof(RawKey) == 8)
            h = static_cast<uint32_t>((to_bits(key) * 0x9E3779B97F4A7C15ULL) >> 32);
        else if constexpr (sizeof(RawKey) == 4)
            h = to_bits(key) * 0x9E3779B9U;
        else if constexpr (sizeof(RawKey) == 2)
            h = static_cast<uint16_t>(to_bits(key) * 0x79B9U);
        else
            h = static_cast<uint32_t>(to_bits(key)) * 0x9E3779B9U;

        if constexpr (std::has_single_bit(NUM_GROUPS))
            return (h & (NUM_GROUPS - 1u)) * KEY_LANES;
        else if constexpr (sizeof(RawKey) == 2)
            return ((uint32_t{h} * NUM_GROUPS) >> 16) * KEY_LANES;
        else
            return static_cast<uint32_t>((uint64_t{h} * NUM_GROUPS) >> 32) * KEY_LANES;
    }

    static __m512i hash_group_simd(__m512i vkeys) noexcept
        requires (NUM_GROUPS * KEY_LANES <= std::numeric_limits<RawKey>::max())
    {
        if constexpr (NUM_GROUPS == 1)
        {
            return Tr::zero();
        }
        else if constexpr (sizeof(RawKey) == 8)
        {
            using Ops64 = Avx512Ops<8>;
            __m512i vh  = Ops64::mullo(vkeys, Ops64::set(0x9E3779B97F4A7C15ULL));

            if constexpr (std::has_single_bit(NUM_GROUPS))
            {
                constexpr uint32_t BITS = std::countr_zero(NUM_GROUPS);
                return Ops64::srli(Ops64::slli(Ops64::srli(vh, 32), 64u - BITS), 64u - BITS - std::countr_zero(KEY_LANES));
            }
            else
            {
                __m512i vh32  = Ops64::srli(vh, 32);
                __m512i vprod = _mm512_mul_epu32(vh32, Ops64::set(uint64_t{NUM_GROUPS}));
                return Ops64::slli(Ops64::srli(vprod, 32), std::countr_zero(KEY_LANES));
            }
        }
        else
        {
            using Ops32 = Avx512Ops<4>;

            if constexpr (sizeof(RawKey) == 4)
            {
                using Ops64 = Avx512Ops<8>;
                __m512i vh  = Ops32::mullo(vkeys, Ops32::set(0x9E3779B9U));

                if constexpr (std::has_single_bit(NUM_GROUPS))
                {
                    constexpr uint32_t BITS = std::countr_zero(NUM_GROUPS);
                    return Ops32::srli(Ops32::slli(vh, 32u - BITS), 32u - BITS - std::countr_zero(KEY_LANES));
                }
                else
                {
                    const __m512i vng = Ops64::set(uint64_t{NUM_GROUPS});
                    __m512i peven     = Ops64::srli(_mm512_mul_epu32(vh, vng), 32);
                    __m512i podd      = _mm512_mul_epu32(Ops64::srli(vh, 32), vng);
                    __m512i vgroup    = Ops32::blend(0xAAAAu, peven, podd);
                    return Ops32::slli(vgroup, std::countr_zero(KEY_LANES));
                }
            }
            else if constexpr (sizeof(RawKey) == 2)
            {
                using Ops16 = Avx512Ops<2>;
                __m512i vh  = Ops16::mullo(vkeys, Ops16::set(0x79B9U));

                if constexpr (std::has_single_bit(NUM_GROUPS))
                {
                    constexpr uint32_t BITS = std::countr_zero(NUM_GROUPS);
                    return Ops16::srli(Ops16::slli(vh, 16u - BITS), 16u - BITS - std::countr_zero(KEY_LANES));
                }
                else
                {
                    __m512i vgroup = _mm512_mulhi_epu16(vh, Ops16::set(static_cast<uint16_t>(NUM_GROUPS)));
                    return Ops16::slli(vgroup, std::countr_zero(KEY_LANES));
                }
            }
            else if constexpr (sizeof(RawKey) == 1)
            {
                using Ops8 = Avx512Ops<1>;

                constexpr auto make_lut = []<size_t Offset>() consteval -> __m512i
                {
                    uint8_t tbl[64]{};
                    for (uint32_t i = 0; i < 64; ++i)
                    {
                        uint32_t h32 = (Offset + i) * 0x9E3779B9U;
                        uint32_t grp = std::has_single_bit(NUM_GROUPS)
                                         ? (h32 & (NUM_GROUPS - 1u))
                                         : static_cast<uint32_t>((uint64_t{h32} * NUM_GROUPS) >> 32);
                        tbl[i]       = static_cast<uint8_t>(grp * KEY_LANES);
                    }
                    return std::bit_cast<__m512i>(tbl);
                };

                static constexpr __m512i LUT_0_LO = make_lut.template operator()<0>();
                static constexpr __m512i LUT_0_HI = make_lut.template operator()<64>();
                static constexpr __m512i LUT_1_LO = make_lut.template operator()<128>();
                static constexpr __m512i LUT_1_HI = make_lut.template operator()<192>();

                __m512i lo = _mm512_permutex2var_epi8(LUT_0_LO, vkeys, LUT_0_HI);
                __m512i hi = _mm512_permutex2var_epi8(LUT_1_LO, vkeys, LUT_1_HI);
                return Ops8::blend(_mm512_movepi8_mask(vkeys), lo, hi);
            }
        }
    }

    static __m512i probe_dist_simd(__m512i vkeys, uint32_t group) noexcept
    {
        using Ops           = Avx512Ops<sizeof(RawKey)>;
        const __m512i vhome = hash_group_simd(vkeys);
        const __m512i vgrp  = Ops::set(static_cast<RawKey>(group));
        const __m512i vcap  = Ops::set(static_cast<RawKey>(ACTUAL_CAP));

        __m512i vdiff = Ops::sub(vgrp, vhome);
        MaskT wrapped = Tr::cmplt(vgrp, vhome);
        return Ops::add(vdiff, wrapped, vdiff, vcap);
    }

    __m512i load_group(uint32_t group) const noexcept
    {
        [[assume(group < ACTUAL_CAP && (group % KEY_LANES) == 0)]];
        return Tr::load(&keys[group]);
    }

    template <uint32_t STEP >
    static constexpr uint32_t next_slot(uint32_t idx) noexcept
    {
        if constexpr (std::has_single_bit(ACTUAL_CAP))
        {
            return (idx + STEP) & (ACTUAL_CAP - 1u);
        }
        else
        {
            uint32_t next = idx + STEP;
            return next & -uint32_t(next != ACTUAL_CAP);
        }
    }

    template <typename Fn>
    bool find_slot(this auto &&self, KeyT key, Fn &&fn)
    {
        if (!is_valid_key(key)) [[unlikely]]
            return false;

        uint32_t group        = hash_group(key);
        uint32_t cur_dist     = 0;
        const __m512i vtarget = Tr::set(to_bits(key));
        const __m512i vempty  = Tr::set(RAW_EMPTY);

        while (true)
        {
            [[assume(group < ACTUAL_CAP && (group % KEY_LANES) == 0)]];
            __m512i vkeys = self.load_group(group);

            if (MaskT match = Tr::cmpeq(vkeys, vtarget); match != 0)
            {
                uint32_t slot = group + std::countr_zero(match);
                [[assume(slot < ACTUAL_CAP)]];
                if constexpr (std::is_void_v<std::invoke_result_t<Fn, decltype(std::forward_like<decltype(self)>(self.values[slot]))>>)
                {
                    std::forward<Fn>(fn)(std::forward_like<decltype(self)>(self.values[slot]));
                    return true;
                }
                else
                {
                    return std::forward<Fn>(fn)(std::forward_like<decltype(self)>(self.values[slot]));
                }
            }

            if (Tr::cmpeq(vkeys, vempty) != 0)
            {
                return false;
            }

            if (cur_dist > 0 && Tr::cmplt(probe_dist_simd(vkeys, group), Tr::set(static_cast<RawKey>(cur_dist))) != 0)
            {
                return false;
            }

            group = next_slot<KEY_LANES>(group);
            cur_dist += KEY_LANES;
            if (cur_dist >= ACTUAL_CAP) [[unlikely]]
                return false;
        }
    }


public:
    SimdBucketHashMap()
    {
        for (uint32_t i = 0; i < ACTUAL_CAP; ++i)
        {
            keys[i] = EMPTY_KEY;
        }
    }

    static constexpr uint32_t capacity() noexcept { return ACTUAL_CAP; }
    uint32_t size() const noexcept { return count; }
    bool empty() const noexcept { return count == 0; }
    bool full() const noexcept { return count == ACTUAL_CAP; }

    template <std::invocable<const ValueT &> Fn>
    bool find(KeyT key, Fn &&fn) const
    {
        return find_slot(key, std::forward<Fn>(fn));
    }

    template <std::invocable<ValueT &> Fn>
    bool modify(KeyT key, Fn &&fn)
    {
        return find_slot(key, std::forward<Fn>(fn));
    }

    template <std::invocable<> Fn>
    auto insert(KeyT key, Fn &&make_value)
    {
        using RetT = std::remove_cvref_t<std::invoke_result_t<Fn>>;

        if (!is_valid_key(key)) [[unlikely]]
            return RetT{};

        const uint32_t home   = hash_group(key);
        uint32_t group        = home;
        uint32_t cur_dist     = 0;
        uint32_t lane         = 0;
        const __m512i vtarget = Tr::set(to_bits(key));
        const __m512i vempty  = Tr::set(RAW_EMPTY);

        while (true)
        {
            [[assume(group < ACTUAL_CAP && (group % KEY_LANES) == 0)]];
            __m512i vkeys = load_group(group);

            if (MaskT match = Tr::cmpeq(vkeys, vtarget); match != 0)
            {
                return RetT{values[group + std::countr_zero(match)]};
            }

            MaskT empty_mask = Tr::cmpeq(vkeys, vempty);

            if (cur_dist > 0)
            {
                MaskT richer = static_cast<MaskT>(~empty_mask) &
                            Tr::cmplt(probe_dist_simd(vkeys, group), Tr::set(static_cast<RawKey>(cur_dist)));
                if (richer != 0)
                {
                    lane = std::countr_zero(richer);
                    break;
                }
            }

            if (empty_mask != 0)
            {
                uint32_t slot = group + std::countr_zero(empty_mask);
                auto res = std::forward<Fn>(make_value)();
                if constexpr (is_template<decltype(res), std::optional>)
                {
                    if (!res) [[unlikely]]
                        return res;
                    keys[slot]   = key;
                    values[slot] = *res;
                }
                else
                {
                    keys[slot]   = key;
                    values[slot] = res;
                }
                ++count;
                return res;
            }

            group = next_slot<KEY_LANES>(group);
            cur_dist += KEY_LANES;
            if (cur_dist >= ACTUAL_CAP) [[unlikely]]
            {
                group = home;
                lane  = 0u;
                break;
            }
        }
        
        if (count == ACTUAL_CAP) [[unlikely]]
        {
            [] [[noreturn, gnu::cold, gnu::noinline]] ()
            {
                throw std::overflow_error("SimdBucketHashMap is full");
            }();
        }

        auto res = std::forward<Fn>(make_value)();
        if constexpr (is_template<decltype(res), std::optional>)
        {
            if (!res) [[unlikely]]
                return res;
        }
        ++count;

        KeyT cur_k   = key;
        ValueT cur_v = [&] 
        {
            if constexpr (is_template<decltype(res), std::optional>)
                return *res;
            else
                return res;
        }();

        auto block_empty_mask = [&](uint32_t b, uint64_t act_64) noexcept -> uint64_t
        {
            template for (constexpr uint32_t r : std::views::iota(0U, BLOCK_REGS))
            {
                constexpr uint32_t R_OFF = r * KEY_LANES;
                uint32_t g               = b + R_OFF;
                if (auto act = static_cast<MaskT>(act_64 >> R_OFF); act != 0)
                {
                    MaskT em = Tr::cmpeq(load_group(g), vempty) & act;
                    if (em != 0)
                        return uint64_t{em} << R_OFF;
                }
            }
            return 0;
        };

        auto shift_block = [&](uint32_t b, uint32_t pos, uint32_t end, KeyT k_in, ValueT v_in) noexcept -> std::pair<KeyT, ValueT> 
        {
            [[assume(b < ACTUAL_CAP && (b % BLOCK_LANES) == 0 && pos <= end && end < BLOCK_LANES)]];

            KeyT evicted_k   = keys[b + end];
            ValueT evicted_v = std::move(values[b + end]);

            uint64_t full_mask = _bzhi_u64((UINT64_MAX << 1) << pos, end + 1u);

            auto simd_shift = [&]<uint32_t REG_LANES>(auto * __restrict arr) noexcept 
            {
                using ETr                   = RegTraits<std::remove_pointer_t<decltype(arr)>>;
                using MaskT                 = typename ETr::MaskT;
                constexpr uint32_t NUM_REGS = BLOCK_LANES / REG_LANES;
                auto *dst                   = &arr[b + (NUM_REGS - 1u) * REG_LANES];
                __m512i cur                 = ETr::load(dst);

                template for (constexpr uint32_t I : std::views::iota(0u, NUM_REGS - 1u))
                {
                    constexpr uint32_t R = NUM_REGS - 1u - I;
                    auto m               = static_cast<MaskT>(full_mask >> (R * REG_LANES));
                    __m512i prev         = ETr::load(dst - REG_LANES);
                    ETr::store(dst, ETr::alignr_right1(cur, m, prev));
                    cur = prev;
                    dst -= REG_LANES;
                }

                auto first_m = static_cast<MaskT>(full_mask);
                ETr::store(dst, ETr::alignr_right1(cur, first_m, cur));
            };

            simd_shift.template operator()<KEY_LANES>(keys);

            if constexpr (SimdRegElem<ValueT, VAL_LANES>)
            {
                simd_shift.template operator()<VAL_LANES>(values);
            }
            else
            {
                uint32_t end = 63u - std::countl_zero(full_mask | (1ULL << pos));
                std::move_backward(&values[b + pos], &values[b + end], &values[b + end + 1u]);
            }

            keys[b + pos]   = k_in;
            values[b + pos] = std::move(v_in);

            return {evicted_k, std::move(evicted_v)};
        };

        const uint32_t start_idx = group + lane;
        auto [blk, block_lane]   = align_split(start_idx, BLOCK_LANES);
        const uint64_t blk_mask  = _bzhi_u64(UINT64_MAX, BLOCK_LANES);
        uint64_t act_64          = blk_mask ^ _bzhi_u64(UINT64_MAX, block_lane + 1u);

        while (true)
        {
            uint64_t em = block_empty_mask(blk, act_64);
            if (em != 0) [[likely]]
            {
                shift_block(blk, block_lane, std::countr_zero(em), cur_k, std::move(cur_v));
                return res;
            }

            std::tie(cur_k, cur_v) = shift_block(blk, block_lane, BLOCK_LANES - 1u, cur_k, std::move(cur_v));
            blk        = next_slot<BLOCK_LANES>(blk);
            block_lane = 0u;
            act_64     = blk_mask;
        }
    }

    template <typename... Args>
        requires std::constructible_from<ValueT, Args...>
    ValueT insert(KeyT key, Args &&...args)
    {
        return insert(key, return_value<ValueT>(std::forward<Args>(args)...));
    }

    template <std::invocable<ValueT &> Fn>
    bool erase(KeyT key, Fn &&fn)
    {
        if (!is_valid_key(key)) [[unlikely]]
            return false;

        uint32_t group        = hash_group(key);
        uint32_t cur_dist     = 0;
        const __m512i vtarget = Tr::set(to_bits(key));
        const __m512i vempty  = Tr::set(RAW_EMPTY);

        uint32_t lane;
        while (true)
        {
            [[assume(group < ACTUAL_CAP && (group % KEY_LANES) == 0)]];
            auto vkeys = load_group(group);

            if (MaskT match = Tr::cmpeq(vkeys, vtarget); match != 0)
            {
                lane = std::countr_zero(match);
                if constexpr (std::is_same_v<std::invoke_result_t<Fn, ValueT &>, bool>)
                {
                    if (!std::forward<Fn>(fn)(values[group + lane]))
                        return false;
                }
                else
                {
                    std::forward<Fn>(fn)(values[group + lane]);
                }
                break;
            }

            if (Tr::cmpeq(vkeys, vempty) != 0)
                return false;

            if (cur_dist > 0 && Tr::cmplt(probe_dist_simd(vkeys, group), Tr::set(static_cast<RawKey>(cur_dist))) != 0)
                return false;

            group = next_slot<KEY_LANES>(group);
            cur_dist += KEY_LANES;
            if (cur_dist >= ACTUAL_CAP) [[unlikely]]
                return false;
        }

        auto block_stop_mask = [&](uint32_t b, uint64_t act_64) noexcept -> uint64_t
        {
            template for (constexpr uint32_t r : std::views::iota(0U, BLOCK_REGS))
            {
                constexpr uint32_t R_OFF = r * KEY_LANES;
                uint32_t g               = b + R_OFF;
                if (auto act = static_cast<MaskT>(act_64 >> R_OFF); act != 0)
                {
                    __m512i vk = load_group(g);
                    if (MaskT s = (Tr::cmpeq(vk, vempty) | (Tr::cmpeq(hash_group_simd(vk), Tr::set(static_cast<RawKey>(g))) & 1u)) & act; s != 0)
                        return uint64_t{s} << R_OFF;
                }
            }
            return 0;
        };


        auto shift_block = [&](uint32_t b, uint32_t lane_idx, uint32_t end, KeyT key_fill, ValueT val_fill) noexcept 
        {
            uint64_t full_mask = _bzhi_u64(UINT64_MAX << lane_idx, end - 1u);

            auto simd_shift = [&]<uint32_t REG_LANES>(auto * __restrict arr) noexcept 
            {
                using ETr                   = RegTraits<std::remove_pointer_t<decltype(arr)>>;
                using MaskT                 = typename ETr::MaskT;
                constexpr uint32_t NUM_REGS = BLOCK_LANES / REG_LANES;
                auto *dst                   = &arr[b];
                __m512i cur                 = ETr::load(dst);

                template for (constexpr uint32_t R : std::views::iota(0u, NUM_REGS - 1u))
                {
                    auto m       = static_cast<MaskT>(full_mask >> (R * REG_LANES));
                    __m512i next = ETr::load(dst + REG_LANES);
                    ETr::store(dst, ETr::alignr_left1(cur, m, next));
                    cur = next;
                    dst += REG_LANES;
                }

                auto last_m = static_cast<MaskT>(full_mask >> ((NUM_REGS - 1u) * REG_LANES));
                ETr::store(dst, ETr::alignr_left1(cur, last_m, cur));
            };

            simd_shift.template operator()<KEY_LANES>(keys);

            if constexpr (SimdRegElem<ValueT, VAL_LANES>)
            {
                simd_shift.template operator()<VAL_LANES>(values);
            }
            else
            {
                std::move(&values[b + lane_idx + 1u], &values[b + end], &values[b + lane_idx]);
            }

            keys[b + end - 1u]   = std::move(key_fill);
            values[b + end - 1u] = std::move(val_fill);
        };

        const uint32_t start_idx = group + lane;
        auto [blk, block_lane]   = align_split(start_idx, BLOCK_LANES);
        const uint64_t blk_mask  = _bzhi_u64(UINT64_MAX, BLOCK_LANES);
        uint64_t act_64          = blk_mask ^ _bzhi_u64(UINT64_MAX, block_lane + 1u);        
        uint32_t end             = BLOCK_LANES;

        if (uint64_t stop = block_stop_mask(blk, act_64); stop != 0) [[likely]]
        {
            end = std::countr_zero(stop);
        }
        else
        {
            while (true)
            {
                uint32_t ng        = next_slot<BLOCK_LANES>(blk);
                uint32_t rem       = start_idx - ng;
                uint64_t wrap_bit  = uint64_t(rem < BLOCK_LANES) << (align_down(rem, KEY_LANES) & 63u);
                uint64_t next_stop = block_stop_mask(ng, blk_mask) | wrap_bit;

                if ((next_stop & 1ULL) != 0)
                    break;

                shift_block(blk, block_lane, BLOCK_LANES, keys[ng], std::move(values[ng]));
                blk        = ng;
                block_lane = 0u;

                if (next_stop != 0)
                {
                    end = std::countr_zero(next_stop);
                    break;
                }
            }
        }

        shift_block(blk, block_lane, end, EMPTY_KEY, ValueT{});
        --count;
        return true;
    }

    bool erase(KeyT key) noexcept
    {
        return erase(key, [](const ValueT &) noexcept {});
    }
};
