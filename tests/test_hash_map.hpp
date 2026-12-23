#pragma once

#include <cassert>
#include <map>
#include <random>
#include <bit>
#include <vector>
#include <optional>
#include <print>
#include "../hash_map.hpp"


struct Key1
{
    uint8_t id;
    bool operator==(const Key1 &) const = default;
};

struct Key2
{
    uint8_t exchange;
    uint8_t channel;
    bool operator==(const Key2 &) const = default;
};

struct Key4
{
    uint16_t venue;
    uint16_t book;
    bool operator==(const Key4 &) const = default;
};

struct Key8
{
    uint32_t feed;
    uint32_t security_id;
    bool operator==(const Key8 &) const = default;
};

template <IndexableKey KeyT, uint32_t CAPACITY, auto EMPTY_KEY, auto TOMBSTONE>
void run_map_suite(const char *label)
{
    using RawKey = RawKeyOf<KeyT>;
    using Map = SimdBucketHashMap<KeyT, uint32_t, CAPACITY, EMPTY_KEY, TOMBSTONE>;

    constexpr RawKey RAW_EMPTY = std::bit_cast<RawKey>(EMPTY_KEY);
    constexpr RawKey RAW_TOMB = std::bit_cast<RawKey>(TOMBSTONE);
    constexpr uint32_t MAX_LIVE = CAPACITY / 2;

    auto make_key = [](RawKey r) -> KeyT
    {
        return std::bit_cast<KeyT>(r);
    };

    auto valid_raw = [&](RawKey r) -> bool
    {
        return r != RAW_EMPTY && r != RAW_TOMB;
    };

    Map map;
    std::unordered_map<RawKey, uint32_t> ref;

    auto lookup = [&](KeyT k) -> std::optional<uint32_t>
    {
        std::optional<uint32_t> out;
        map.find(k, [&](uint32_t v) { out = v; });
        return out;
    };

    // 1. Boundary keys & double-erase safety
    RawKey k_zero = 0;
    RawKey k_one = 1;
    if (valid_raw(k_zero))
    {
        assert(!lookup(make_key(k_zero)).has_value());
        map.insert(make_key(k_zero), 100);
        assert(lookup(make_key(k_zero)) == 100);
        map.insert(make_key(k_zero), 101); // leaves existing value untouched
        assert(lookup(make_key(k_zero)) == 100);

        uint32_t erased_val = 0;
        assert(map.erase(make_key(k_zero), [&](uint32_t v) { erased_val = v; }));
        assert(erased_val == 100);
        assert(!map.erase(make_key(k_zero)));
        assert(!lookup(make_key(k_zero)).has_value());
    }
    if (valid_raw(k_one))
    {
        map.insert(make_key(k_one), 202);
        assert(lookup(make_key(k_one)) == 202);
        assert(map.erase(make_key(k_one)));
        assert(!lookup(make_key(k_one)).has_value());
    }


    // 2. Group overflow + tombstone recycling + in-place update without duplicates
    std::vector<RawKey> seq_keys;
    for (uint32_t i = 0; seq_keys.size() < MAX_LIVE; ++i)
    {
        RawKey candidate = static_cast<RawKey>(i * 3 + 2);
        if (valid_raw(candidate))
        {
            seq_keys.push_back(candidate);
        }
    }

    for (uint32_t i = 0; i < seq_keys.size(); ++i)
    {
        map.insert(make_key(seq_keys[i]), i + 10);
        ref[seq_keys[i]] = i + 10;
    }
    for (uint32_t i = 0; i < seq_keys.size(); i += 2)
    {
        map.erase(make_key(seq_keys[i]));
        ref.erase(seq_keys[i]);
    }
    for (uint32_t i = 1; i < seq_keys.size(); i += 2)
    {
        map.insert(make_key(seq_keys[i]), i + 5000);
    }
    for (const auto &[rk, rv] : ref)
    {
        assert(lookup(make_key(rk)) == rv);
    }
    for (uint32_t i = 1; i < seq_keys.size(); i += 2)
    {
        assert(map.erase(make_key(seq_keys[i])));
        assert(!lookup(make_key(seq_keys[i])).has_value());
    }
    ref.clear();


    // 3. 50,000-step randomized differential fuzzing
    std::mt19937_64 rng(9001);
    std::vector<RawKey> pool;
    pool.reserve(CAPACITY * 2);
    while (pool.size() < CAPACITY * 2)
    {
        RawKey candidate = static_cast<RawKey>(rng());
        if (valid_raw(candidate))
        {
            pool.push_back(candidate);
        }
    }

    for (uint32_t step = 0; step < 50000; ++step)
    {
        RawKey rk = pool[rng() % pool.size()];
        uint32_t op = rng() % 10;

        if (op < 5)
        {
            if (ref.size() < MAX_LIVE || ref.contains(rk))
            {
                uint32_t val = static_cast<uint32_t>(rng());
                map.insert(make_key(rk), val);
                ref.emplace(rk, val);
            }
        }
        else if (op < 8)
        {
            map.erase(make_key(rk));
            ref.erase(rk);
        }
        else
        {
            auto it = ref.find(rk);
            std::optional<uint32_t> expected = (it == ref.end()) ? std::nullopt : std::optional<uint32_t>{it->second};

            assert(lookup(make_key(rk)) == expected);
        }

        if ((step & 255) == 0)
        {
            for (const auto &[k, v] : ref)
            {
                assert(lookup(make_key(k)) == v);
            }
        }
    }

    for (const auto &[k, v] : ref)
    {
        assert(lookup(make_key(k)) == v);
    }

    std::println("[PASS] {}", label);
}

void test_hash_map()
{
    run_map_suite<uint8_t, 64, uint8_t{0xFF}, uint8_t{0xFE}>("HashMap uint8_t (1B, single-group cap 64)");
    run_map_suite<uint16_t, 128, uint16_t{0xFFFF}, uint16_t{0xFFFE}>("HashMap uint16_t (2B, cap 128)");
    run_map_suite<uint32_t, 512, ~0U, ~1U>("HashMap uint32_t (4B, cap 512)");
    run_map_suite<uint64_t, 512, ~0ULL, ~1ULL>("HashMap uint64_t (8B, cap 512)");

    run_map_suite<Key1, 128, Key1{0x00}, Key1{0x01}>("HashMap Key1 struct (1B, custom sentinels 0x00/0x01)");
    run_map_suite<Key2, 256, Key2{0xFF, 0xFF}, Key2{0xFF, 0xFE}>("HashMap Key2 struct (2B, custom sentinels)");
    run_map_suite<Key4, 512, Key4{0xFFFF, 0xFFFF}, Key4{0xFFFF, 0xFFFE}>("HashMap Key4 struct (4B, custom sentinels)");
    run_map_suite<Key8, 512, Key8{0xFFFFFFFF, 0xFFFFFFFF}, Key8{0xFFFFFFFF, 0xFFFFFFFE}>("HashMap Key8 struct (8B, custom sentinels)");
}
