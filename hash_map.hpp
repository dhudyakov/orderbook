#pragma once

#include <optional>
#include <simd>
#include <span>
#include <bit>
#include <utility>
#include <stdexcept>
#include "avx512_ops.hpp"
#include "meta_helpers.hpp"

template <
    IndexableKey KeyT,
    typename ValueT,
    uint32_t CAPACITY,
    KeyT EMPTY_KEY,
    KeyT TOMBSTONE>
    requires (CAPACITY >= 1 &&
              to_bits(EMPTY_KEY) != to_bits(TOMBSTONE))
class SimdBucketHashMap
{
    using RawKey = RawKeyOf<KeyT>;
    using KeyVec = std::simd::vec<RawKey>;

    static constexpr auto     RAW_EMPTY    = to_bits(EMPTY_KEY);
    static constexpr auto     RAW_TOMB     = to_bits(TOMBSTONE);
    static constexpr uint32_t LANES        = KeyVec::size();
    static constexpr uint32_t ACTUAL_CAP   = align_up(CAPACITY, LANES);
    static constexpr uint32_t NUM_GROUPS   = ACTUAL_CAP / LANES;
    static constexpr uint32_t INVALID_SLOT = UINT32_MAX;

    alignas(64) KeyT   keys[ACTUAL_CAP];
    alignas(64) ValueT values[ACTUAL_CAP]{};

    static constexpr uint32_t hash_group(const KeyT &key)
    {
        [[assume(is_valid_key(key))]];
        if constexpr (NUM_GROUPS == 1)
        {
            return 0;
        }
        else
        {
            uint64_t h = to_bits(key) * 0x9E3779B97F4A7C15ULL;
            uint32_t group = (static_cast<uint32_t>(h >> 32) % NUM_GROUPS) * LANES;
            [[assume(group < ACTUAL_CAP && (group % LANES) == 0)]];
            return group;
        }
    }

    static KeyVec load_group(const KeyT *ptr) noexcept
    {
        [[assume(reinterpret_cast<uintptr_t>(ptr) % alignof(KeyVec) == 0)]];
        return std::simd::unchecked_load<KeyVec>(
            std::span<const RawKey, LANES>(reinterpret_cast<const RawKey *>(ptr), LANES),
            std::simd::flag_aligned);
    }

    template <typename Fn>
    bool find_slot(this auto &&self, const KeyT &key, Fn &&fn)
    {
        if (!is_valid_key(key)) [[unlikely]]
            return false;

        uint32_t group             = hash_group(key);
        const uint32_t start_group = group;
        KeyVec target(to_bits(key));
        KeyVec vempty(RAW_EMPTY);

        while (true)
        {
            [[assume(group < ACTUAL_CAP && (group % LANES) == 0)]];
            KeyVec vkeys = load_group(&self.keys[group]);

            if (auto match = to_bits(vkeys == target); match != 0)
            {
                uint32_t slot = group + std::countr_zero(match);
                [[assume(slot < ACTUAL_CAP)]];
                if constexpr (std::is_void_v<std::invoke_result_t<Fn, uint32_t, KeyVec>>)
                {
                    std::forward<Fn>(fn)(slot, vkeys);
                    return true;
                }
                else
                {
                    return std::forward<Fn>(fn)(slot, vkeys);
                }
            }
            if (std::simd::any_of(vkeys == vempty))
            {
                return false;
            }
            group += LANES;
            if (group == ACTUAL_CAP)
                group = 0;
            if (group == start_group) [[unlikely]]
                return false;
        }
    }


    static constexpr bool is_valid_key(const KeyT &key) noexcept
    {
        auto raw = to_bits(key);
        return raw != RAW_EMPTY && raw != RAW_TOMB;
    }

public:
    SimdBucketHashMap()
    {
        for (uint32_t i = 0; i < ACTUAL_CAP; ++i)
        {
            keys[i] = EMPTY_KEY;
        }
    }

    template <std::invocable<const ValueT &> Fn>
    bool find(const KeyT &key, Fn &&fn) const
    {
        return find_slot(key, [&](uint32_t slot, KeyVec)
        {
            return std::forward<Fn>(fn)(values[slot]);
        });
    }

    template <std::invocable<> Fn>
    auto insert(const KeyT &key, Fn &&make_value) -> decltype(auto)
    {
        using RetT = std::remove_cvref_t<std::invoke_result_t<Fn>>;

        if (!is_valid_key(key)) [[unlikely]]
            return RetT{};

        uint32_t group             = hash_group(key);
        const uint32_t start_group = group;
        KeyVec target(to_bits(key));
        KeyVec vempty(RAW_EMPTY);
        KeyVec vtomb(RAW_TOMB);
        uint32_t first_tomb_slot = INVALID_SLOT;

        auto commit = [&](uint32_t slot) -> RetT
        {
            [[assume(slot < ACTUAL_CAP)]];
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
            return res;
        };

        while (true)
        {
            [[assume(group < ACTUAL_CAP && (group % LANES) == 0)]];
            KeyVec vkeys = load_group(&keys[group]);

            if (auto match = to_bits(vkeys == target); match != 0)
            {
                uint32_t slot = group + std::countr_zero(match);
                [[assume(slot < ACTUAL_CAP)]];
                return RetT{values[slot]};
            }
            if (first_tomb_slot == INVALID_SLOT)
            {
                if (auto tomb_mask = to_bits(vkeys == vtomb); tomb_mask != 0)
                {
                    first_tomb_slot = group + std::countr_zero(tomb_mask);
                    [[assume(first_tomb_slot < ACTUAL_CAP)]];
                }
            }

            if (auto empty_mask = to_bits(vkeys == vempty); empty_mask != 0)
            {
                uint32_t slot = (first_tomb_slot != INVALID_SLOT)
                                    ? first_tomb_slot
                                    : group + std::countr_zero(empty_mask);
                return commit(slot);
            }

            group += LANES;
            if (group == ACTUAL_CAP)
                group = 0;

            if (group == start_group) [[unlikely]]
            {
                if (first_tomb_slot != INVALID_SLOT)
                    return commit(first_tomb_slot);

                [] [[noreturn, gnu::cold, gnu::noinline]] ()
                {
                    throw std::overflow_error("SimdBucketHashMap is full");
                }();
            }
        }
    }

    template <typename... Args>
        requires (std::constructible_from<ValueT, Args...>)
    ValueT insert(const KeyT &key, Args &&...args)
    {
        return insert(key, [&] { return ValueT(std::forward<Args>(args)...); });
    }

    template <std::invocable<ValueT &> Fn>
    bool modify(const KeyT &key, Fn &&fn)
    {
        return find_slot(key, [&](uint32_t slot, KeyVec)
        {
            return std::forward<Fn>(fn)(values[slot]);
        });
    }

    template <std::invocable<ValueT &> Fn>
    bool erase(const KeyT &key, Fn &&fn)
    {
        return find_slot(key, [&](uint32_t slot, KeyVec vkeys)
        {
            if constexpr (std::is_same_v<std::invoke_result_t<Fn, ValueT &>, bool>)
            {
                if (std::forward<Fn>(fn)(values[slot]))
                {
                    bool has_empty = std::simd::any_of(vkeys == KeyVec(RAW_EMPTY));
                    keys[slot] = has_empty ? EMPTY_KEY : TOMBSTONE;
                }
            }
            else
            {
                bool has_empty = std::simd::any_of(vkeys == KeyVec(RAW_EMPTY));
                std::forward<Fn>(fn)(values[slot]);
                keys[slot] = has_empty ? EMPTY_KEY : TOMBSTONE;
            }
        });
    }

    bool erase(const KeyT &key) noexcept
    {
        return erase(key, [](const ValueT &) noexcept {});
    }

};
