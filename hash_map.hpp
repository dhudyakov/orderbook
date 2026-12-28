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

        return (h % NUM_GROUPS) * KEY_LANES;
    }


    static __m512i hash_group_simd(__m512i vkeys) noexcept
        requires (NUM_GROUPS * KEY_LANES <= std::numeric_limits<RawKey>::max()) &&
                 (std::has_single_bit(NUM_GROUPS) || (NUM_GROUPS <= (1u << 31)))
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
                __m512i vh32             = Ops64::srli(vh, 32);
                constexpr uint32_t L     = std::bit_width(NUM_GROUPS - 1u);
                constexpr uint64_t MAGIC = ((1ULL << (32u + L)) + NUM_GROUPS - 1ULL) / NUM_GROUPS;
                constexpr uint32_t M_LO  = static_cast<uint32_t>(MAGIC);
                __m512i vt               = Ops64::srli(_mm512_mul_epu32(vh32, Ops64::set(M_LO)), 32);
                __m512i vq               = Ops64::srli(Ops64::add(vt, Ops64::srli(Ops64::sub(vh32, vt), 1)), L - 1u);
                __m512i vrem             = Ops64::sub(vh32, Ops64::mullo(vq, Ops64::set(uint64_t{NUM_GROUPS})));
                return Ops64::slli(vrem, std::countr_zero(KEY_LANES));
            }
        }
        else
        {
            using Ops32      = Avx512Ops<4>;

            if constexpr (sizeof(RawKey) == 4)
            {
                using Ops64 = Avx512Ops<8>;
                __m512i vh = Ops32::mullo(vkeys, Ops32::set(0x9E3779B9U));

                if constexpr (std::has_single_bit(NUM_GROUPS))
                {
                    constexpr uint32_t BITS = std::countr_zero(NUM_GROUPS);
                    return Ops32::srli(Ops32::slli(vh, 32u - BITS), 32u - BITS - std::countr_zero(KEY_LANES));
                }
                else
                {
                    constexpr uint32_t L     = std::bit_width(NUM_GROUPS - 1u);
                    constexpr uint64_t MAGIC = ((1ULL << (32u + L)) + NUM_GROUPS - 1ULL) / NUM_GROUPS;
                    constexpr uint32_t M_LO  = static_cast<uint32_t>(MAGIC);
                    const __m512i vm         = Ops32::set(M_LO);

                    __m512i teven = Ops64::srli(_mm512_mul_epu32(vh, vm), 32);
                    __m512i qeven = Ops32::srli(Ops32::add(teven, Ops32::srli(Ops32::sub(vh, teven), 1)), L - 1u);

                    __m512i vodd  = Ops64::srli(vh, 32);
                    __m512i todd  = _mm512_mul_epu32(vodd, vm);
                    __m512i qodd  = Ops32::srli(Ops32::add(todd, Ops32::srli(Ops32::sub(vh, todd), 1)), L - 1u);

                    __m512i vquot = Ops32::blend(0xAAAAu, qeven, qodd);
                    __m512i vrem  = Ops32::sub(vh, Ops32::mullo(vquot, Ops32::set(NUM_GROUPS)));
                    return Ops32::slli(vrem, std::countr_zero(KEY_LANES));                }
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
                    constexpr uint32_t L     = std::bit_width(NUM_GROUPS - 1u);
                    constexpr uint32_t MAGIC = ((1u << (16u + L)) + NUM_GROUPS - 1u) / NUM_GROUPS;
                    constexpr uint16_t M_LO  = static_cast<uint16_t>(MAGIC);
                    __m512i vt               = _mm512_mulhi_epu16(vh, Ops16::set(M_LO));
                    __m512i vq               = Ops16::srli(Ops16::add(vt, Ops16::srli(Ops16::sub(vh, vt), 1)), L - 1u);
                    __m512i vrem             = Ops16::sub(vh, Ops16::mullo(vq, Ops16::set(static_cast<uint16_t>(NUM_GROUPS))));
                    return Ops16::slli(vrem, std::countr_zero(KEY_LANES));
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
                        tbl[i]       = static_cast<uint8_t>((h32 % NUM_GROUPS) * KEY_LANES);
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

    static constexpr uint32_t next_group(uint32_t g) noexcept
    {
        if constexpr (std::has_single_bit(ACTUAL_CAP))
            return (g + KEY_LANES) & (ACTUAL_CAP - 1u);
        else
            return (g + KEY_LANES == ACTUAL_CAP) ? 0u : (g + KEY_LANES);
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

            group = next_group(group);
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

            group = next_group(group);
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
        ValueT cur_v = [&] {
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
                if (MaskT act = _bextr_u64(act_64, R_OFF, KEY_LANES); act != 0)
                {
                    MaskT em = Tr::cmpeq(load_group(g), vempty) & act;
                    if (em != 0)
                        return uint64_t{em} << R_OFF;
                }
            }
            return 0;
        };

        auto shift_block = []<typename ElemT, size_t N>(auto reg_lanes, ElemT (&arr)[N], uint32_t b, uint32_t pos, uint32_t end, ElemT fill) noexcept -> ElemT
            requires (BLOCK_LANES % reg_lanes == 0)
        {
            [[assume(b < N && (b % BLOCK_LANES) == 0 && pos <= end && end < BLOCK_LANES)]];
            constexpr uint32_t NUM_REGS = BLOCK_LANES / reg_lanes;

            auto [target_reg, lane] = div_rem(pos, reg_lanes);
            uint32_t last_reg       = end / reg_lanes;
            [[assume(target_reg <= last_reg && last_reg < NUM_REGS)]];

            ElemT evicted = std::move(arr[b + end]);
            if constexpr (SimdRegElem<ElemT, reg_lanes>)
            {
                using ETr        = RegTraits<ElemT>;
                uint32_t cur_grp = b + last_reg * reg_lanes;
                __m512i cur      = ETr::load(&arr[cur_grp]);
                uint64_t mask    = _bzhi_u64(UINT64_MAX, end - last_reg * reg_lanes + 1u);

                for (uint32_t r = last_reg; r > target_reg; --r)
                {
                    __m512i prev = ETr::load(&arr[cur_grp - reg_lanes]);
                    ETr::store(&arr[cur_grp], ETr::alignr_right1(cur, mask, prev));
                    cur      = prev;
                    cur_grp -= reg_lanes;
                    mask     = UINT64_MAX;
                }

                ETr::store(&arr[cur_grp], ETr::set_lane(ETr::alignr_right1(cur, mask & (~1ULL << lane), cur), lane, to_bits(fill)));
            }
            else
            {
                [[assume(end - pos < BLOCK_LANES)]];
                for (uint32_t i = end; i > pos; --i)
                    arr[b + i] = std::move(arr[b + i - 1u]);
                arr[b + pos] = std::move(fill);
            }
            return evicted;
        };
        const uint32_t start_idx = group + lane;
        auto [blk, block_lane] = align_split(start_idx, BLOCK_LANES);
        uint64_t act_64 = _bzhi_u64(UINT64_MAX, BLOCK_LANES) ^ _bzhi_u64(UINT64_MAX, block_lane);

        while (true)
        {
            uint64_t em  = block_empty_mask(blk, act_64);
            uint32_t ng  = (blk + BLOCK_LANES < ACTUAL_CAP) ? (blk + BLOCK_LANES) : 0u;
            uint32_t end = em ? std::countr_zero(em) : (BLOCK_LANES - 1u);

            cur_k = shift_block(std::cw<KEY_LANES>, keys,   blk, block_lane, end, cur_k);
            cur_v = shift_block(std::cw<VAL_LANES>, values, blk, block_lane, end, std::move(cur_v));

            if (em != 0) [[likely]]
                return res;

            blk        = ng;
            block_lane = 0u;
            act_64     = _bzhi_u64(UINT64_MAX, BLOCK_LANES);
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

            group = next_group(group);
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
                if (MaskT act = _bextr_u64(act_64, R_OFF, KEY_LANES); act != 0)
                {
                    __m512i vk = load_group(g);
                    if (MaskT s = (Tr::cmpeq(vk, vempty) | (Tr::cmpeq(hash_group_simd(vk), Tr::set(static_cast<RawKey>(g))) & 1u)) & act; s != 0)
                        return uint64_t{s} << R_OFF;
                }
            }
            return 0;
        };


        auto shift_block = []<typename ElemT, size_t N>(auto reg_lanes, ElemT (&arr)[N], uint32_t b, uint32_t pos, uint32_t end, ElemT fill) noexcept -> ElemT
            requires (BLOCK_LANES % reg_lanes == 0)
        {
            [[assume(b < N && (b % BLOCK_LANES) == 0 && pos < end && end <= BLOCK_LANES)]];
            constexpr uint32_t NUM_REGS = BLOCK_LANES / reg_lanes;

            auto [target_reg, lane] = div_rem(pos, reg_lanes);
            uint32_t last_reg       = (end - 1u) / reg_lanes;
            [[assume(target_reg <= last_reg && last_reg < NUM_REGS)]];

            ElemT evicted = std::move(arr[b + pos]);
            if constexpr (SimdRegElem<ElemT, reg_lanes>)
            {
                using ETr        = RegTraits<ElemT>;
                uint32_t cur_grp = b + target_reg * reg_lanes;
                __m512i cur      = ETr::load(&arr[cur_grp]);
                uint64_t mask    = UINT64_MAX << lane;

                for (uint32_t r = target_reg; r < last_reg; ++r)
                {
                    __m512i next = ETr::load(&arr[cur_grp + reg_lanes]);
                    ETr::store(&arr[cur_grp], ETr::alignr_left1(cur, mask, next));
                    cur      = next;
                    cur_grp += reg_lanes;
                    mask     = UINT64_MAX;
                }

                uint32_t last_end = end - last_reg * reg_lanes;
                ETr::store(&arr[cur_grp], ETr::set_lane(ETr::alignr_left1(cur, _bzhi_u64(mask, last_end), cur), last_end - 1u, to_bits(fill)));
            }
            else
            {
                [[assume(end - pos - 1 < BLOCK_LANES)]];
                for (uint32_t i = pos + 1; i < end; ++i)
                    arr[b + i - 1] = std::move(arr[b + i]);
                arr[b + end - 1] = std::move(fill);
            }
            return evicted;
        };

        const uint32_t start_idx = group + lane;
        auto [blk, block_lane] = align_split(start_idx, BLOCK_LANES);
        uint64_t act_64 = _bzhi_u64(UINT64_MAX, BLOCK_LANES) ^ _bzhi_u64(UINT64_MAX, block_lane + 1u);
        uint64_t stop = block_stop_mask(blk, act_64);

        while (true)
        {
            uint32_t end       = stop ? std::countr_zero(stop) : BLOCK_LANES;
            uint32_t ng        = (blk + BLOCK_LANES < ACTUAL_CAP) ? (blk + BLOCK_LANES) : 0u;
            uint32_t rem       = start_idx - ng;
            uint64_t wrap_bit  = (rem < BLOCK_LANES) ? (1ULL << align_down(rem, KEY_LANES)) : 0ULL;
            uint64_t next_stop = 0;

            if ((stop != 0) || (_bextr_u64(next_stop = block_stop_mask(ng, UINT64_MAX) | wrap_bit, 0, 1) != 0)) [[likely]]
            {
                shift_block(std::cw<KEY_LANES>, keys,   blk, block_lane, end, EMPTY_KEY);
                shift_block(std::cw<VAL_LANES>, values, blk, block_lane, end, ValueT{});
                --count;
                return true;
            }

            shift_block(std::cw<KEY_LANES>, keys,   blk, block_lane, end, keys[ng]);
            shift_block(std::cw<VAL_LANES>, values, blk, block_lane, end, std::move(values[ng]));

            blk        = ng;
            stop       = next_stop;
            block_lane = 0u;
        }

    }

    bool erase(KeyT key) noexcept
    {
        return erase(key, [](const ValueT &) noexcept {});
    }
};
