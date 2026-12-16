#pragma once

#include <optional>
#include <simd>
#include <span>
#include <bit>
#include <utility>
#include <stdexcept>
#include "avx512_ops.hpp"

template <
    IndexableKey KeyT,
    typename ValueT,
    uint32_t CAPACITY,
    KeyT EMPTY_KEY,
    KeyT TOMBSTONE>
    requires((CAPACITY & (CAPACITY - 1)) == 0 &&
             (CAPACITY >= std::simd::vec<RawKeyOf<KeyT>>::size()) &&
             (to_bits(EMPTY_KEY) != to_bits(TOMBSTONE)))
class SimdBucketHashMap
{
    using RawKey   = RawKeyOf<KeyT>;
    using KeyVec   = std::simd::vec<RawKey>;

    static constexpr auto   RAW_EMPTY    = to_bits(EMPTY_KEY);
    static constexpr auto   RAW_TOMB     = to_bits(TOMBSTONE);
    static constexpr uint32_t LANES        = KeyVec::size();
    static constexpr uint32_t GROUP_MASK   = (CAPACITY - 1) & ~(LANES - 1);
    static constexpr uint32_t INVALID_SLOT = UINT32_MAX;

    alignas(64) KeyT   keys[CAPACITY];
    alignas(64) ValueT values[CAPACITY]{};

    static constexpr uint32_t hash_group(const KeyT &key) 
    {
        if constexpr (GROUP_MASK == 0)
        {
            return 0;
        }
        else
        {
            uint64_t h = to_bits(key) * 0x9E3779B97F4A7C15ULL;
            return static_cast<uint32_t>(h >> 32) & GROUP_MASK;
        }
    }

    static KeyVec load_group(const KeyT *ptr) noexcept
    {
        return std::simd::unchecked_load<KeyVec>(
            std::span<const RawKey, LANES>(reinterpret_cast<const RawKey *>(ptr), LANES),
            std::simd::flag_aligned);
    }

private:

    std::pair<uint32_t, bool> find_slot(const KeyT &key) const noexcept
    {
        uint32_t group = hash_group(key);
        KeyVec target(to_bits(key));
        KeyVec vempty(RAW_EMPTY);

        while (true)
        {
            KeyVec vkeys = load_group(&keys[group]);
            
            if (auto match = to_bits(vkeys == target); match != 0)
            {
                return {group + std::countr_zero(match), std::simd::any_of(vkeys == vempty)};
            }
            if (std::simd::any_of(vkeys == vempty))
            {
                return {INVALID_SLOT, false};
            }
            group = (group + LANES) & GROUP_MASK;
        }
    }


public:

    SimdBucketHashMap() 
    {
        for (uint32_t i = 0; i < CAPACITY; ++i)
        {
            keys[i] = EMPTY_KEY;
        }
    }
    
    std::optional<ValueT> find(const KeyT &key) const noexcept
    {
        auto [slot, _] = find_slot(key);
        if (slot == INVALID_SLOT)
        {
            return std::nullopt;
        }
        return values[slot];
    }

    std::optional<ValueT> erase(const KeyT &key) noexcept
    {
        auto [slot, has_empty] = find_slot(key);
        if (slot == INVALID_SLOT)
        {
            return std::nullopt;
        }
        std::optional<ValueT> out{std::move(values[slot])};
        keys[slot] = has_empty ? EMPTY_KEY : TOMBSTONE;
        return out;
    }
    
    template <std::invocable<> Fn>
    ValueT insert(const KeyT &key, Fn &&make_value)
    {
        uint32_t group             = hash_group(key);
        const uint32_t start_group = group;
        KeyVec target(to_bits(key));
        KeyVec vempty(RAW_EMPTY);
        KeyVec vtomb(RAW_TOMB);
        uint32_t first_tomb_slot = INVALID_SLOT;

        while (true)
        {
            KeyVec vkeys = load_group(&keys[group]);

            if (auto match = to_bits(vkeys == target); match != 0)
            {
                return values[group + std::countr_zero(match)];
            }
            if (first_tomb_slot == INVALID_SLOT)
            {
                if (auto tomb_mask = to_bits(vkeys == vtomb); tomb_mask != 0)
                {
                    first_tomb_slot = group + std::countr_zero(tomb_mask);
                }
            }

            if (auto empty_mask = to_bits(vkeys == vempty); empty_mask != 0)
            {
                uint32_t slot = (first_tomb_slot != INVALID_SLOT)
                                    ? first_tomb_slot
                                    : group + std::countr_zero(empty_mask);
                keys[slot]   = key;
                values[slot] = std::forward<Fn>(make_value)();
                return values[slot];
            }

            group = (group + LANES) & GROUP_MASK;
            if (group == start_group) [[unlikely]]
            {
                if (first_tomb_slot != INVALID_SLOT)
                {
                    keys[first_tomb_slot]   = key;
                    values[first_tomb_slot] = std::forward<Fn>(make_value)();
                    return values[first_tomb_slot];
                }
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
    
    bool modify(const KeyT &key, auto &&fn)
    {
        auto [slot, _] = find_slot(key);
        if (slot == INVALID_SLOT)
            return false;
        std::forward<decltype(fn)>(fn)(values[slot]);
        return true;
    }

};
