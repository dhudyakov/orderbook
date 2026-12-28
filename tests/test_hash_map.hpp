#pragma once

#include <cassert>
#include <unordered_map>
#include <random>
#include <bit>
#include <vector>
#include <optional>
#include <print>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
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

struct BigVal
{
    uint64_t a;
    uint32_t b;
    bool operator==(const BigVal &) const = default;
};

template <typename KeyT, uint32_t CAPACITY, KeyT EMPTY_KEY>
void verify_hash_group_exact(const char *label)
{
    using Map = SimdBucketHashMap<KeyT, KeyT, CAPACITY, EMPTY_KEY>;
    using RawKey = RawKeyOf<KeyT>;

    constexpr uint32_t LANES      = 64u / sizeof(RawKey);
    constexpr uint32_t ACTUAL_CAP = Map::capacity();
    constexpr RawKey RAW_EMPTY    = std::bit_cast<RawKey>(EMPTY_KEY);

    constexpr auto hash_group_fn      = &[:find_member(^^Map, "hash_group"):];
    constexpr auto hash_group_simd_fn = &[:find_member(^^Map, "hash_group_simd"):];

    auto check_batch = [&](const std::array<RawKey, LANES> &batch)
    {
        __m512i vkeys = std::bit_cast<__m512i>(batch);
        __m512i vres  = hash_group_simd_fn(vkeys);
        auto simd_out = std::bit_cast<std::array<RawKey, LANES>>(vres);

        for (uint32_t lane = 0; lane < LANES; ++lane)
        {
            if (batch[lane] == RAW_EMPTY)
                continue;
            uint32_t expected = hash_group_fn(std::bit_cast<KeyT>(batch[lane]));
            uint32_t got      = static_cast<uint32_t>(simd_out[lane]);
            if (got != expected)
            {
                std::println("HASH MISMATCH [{}]: lane={} key={:#x} simd={} scalar={} (ACTUAL_CAP={})",
                             label, lane, uint64_t{batch[lane]}, got, expected, ACTUAL_CAP);
                assert(got == expected);
            }
        }
    };

    if constexpr (sizeof(RawKey) <= 2)
    {
        // Exhaustive over all 256 (8-bit) or 65,536 (16-bit) keys
        constexpr uint32_t TOTAL = 1u << (sizeof(RawKey) * 8u);
        for (uint32_t base = 0; base < TOTAL; base += LANES)
        {
            std::array<RawKey, LANES> batch{};
            for (uint32_t lane = 0; lane < LANES; ++lane)
                batch[lane] = static_cast<RawKey>(base + lane);
            check_batch(batch);
        }
    }
    else
    {
        // Boundary sweep + 1,000,000 randomized keys (125,000 vectors) for 32-bit and 64-bit
        std::mt19937_64 rng(0x123456789ABCDEFULL);
        for (uint32_t iter = 0; iter < 125000; ++iter)
        {
            std::array<RawKey, LANES> batch{};
            for (uint32_t lane = 0; lane < LANES; ++lane)
            {
                uint64_t v = (iter < 1024)
                                 ? (uint64_t{iter} * LANES + lane)
                                 : (iter < 2048)
                                       ? (std::numeric_limits<RawKey>::max() - (uint64_t{iter - 1024} * LANES + lane))
                                       : rng();
                batch[lane] = static_cast<RawKey>(v);
            }
            check_batch(batch);
        }
    }

    std::println("[PASS] {}", label);
}

void test_hash_group_simd()
{
    // --- 8-bit keys (LANES = 64): pow2 (1, 2) + Mersenne d = 2^2 - 1 (3) ---
    verify_hash_group_exact<uint8_t,  64,  uint8_t{0xFF}>("hash_group_simd 8-bit d=1 (pow2)");
    verify_hash_group_exact<uint8_t,  128, uint8_t{0xFF}>("hash_group_simd 8-bit d=2 (pow2)");
    verify_hash_group_exact<uint8_t,  192, uint8_t{0xFF}>("hash_group_simd 8-bit d=3 (2^2-1)");

    // --- 16-bit keys (LANES = 32): pow2 + (2^k - 1) + (2^k + 1) + max 16-bit d=2047 ---
    verify_hash_group_exact<uint16_t, 32 * 3,    uint16_t{0xFFFF}>("hash_group_simd 16-bit d=3 (2^2-1)");
    verify_hash_group_exact<uint16_t, 32 * 4,    uint16_t{0xFFFF}>("hash_group_simd 16-bit d=4 (pow2)");
    verify_hash_group_exact<uint16_t, 32 * 5,    uint16_t{0xFFFF}>("hash_group_simd 16-bit d=5 (2^2+1)");
    verify_hash_group_exact<uint16_t, 32 * 7,    uint16_t{0xFFFF}>("hash_group_simd 16-bit d=7 (2^3-1)");
    verify_hash_group_exact<uint16_t, 32 * 9,    uint16_t{0xFFFF}>("hash_group_simd 16-bit d=9 (2^3+1)");
    verify_hash_group_exact<uint16_t, 32 * 1023, uint16_t{0xFFFF}>("hash_group_simd 16-bit d=1023 (2^10-1)");
    verify_hash_group_exact<uint16_t, 32 * 1025, uint16_t{0xFFFF}>("hash_group_simd 16-bit d=1025 (2^10+1)");
    verify_hash_group_exact<uint16_t, 32 * 2047, uint16_t{0xFFFF}>("hash_group_simd 16-bit d=2047 (max 2^11-1)");
    verify_hash_group_exact<uint16_t, 32 * 1024, uint16_t{0xFFFF}>("hash_group_simd 16-bit d=1024 (max pow2)");
    verify_hash_group_exact<uint16_t, 32 * 2046, uint16_t{0xFFFF}>("hash_group_simd 16-bit d=2046 (even L=11)");
    verify_hash_group_exact<uint16_t, 32 * 2047, uint16_t{0xFFFF}>("hash_group_simd 16-bit d=2047 (max 2^11-1)");

    // --- 32-bit keys (LANES = 16): pow2 + (2^k - 1) + (2^k + 1) + large L ---
    verify_hash_group_exact<uint32_t, 16 * 3,     ~0U>("hash_group_simd 32-bit d=3 (2^2-1)");
    verify_hash_group_exact<uint32_t, 16 * 5,     ~0U>("hash_group_simd 32-bit d=5 (2^2+1)");
    verify_hash_group_exact<uint32_t, 16 * 31,    ~0U>("hash_group_simd 32-bit d=31 (2^5-1)");
    verify_hash_group_exact<uint32_t, 16 * 32,    ~0U>("hash_group_simd 32-bit d=32 (pow2)");
    verify_hash_group_exact<uint32_t, 16 * 33,    ~0U>("hash_group_simd 32-bit d=33 (2^5+1)");
    verify_hash_group_exact<uint32_t, 16 * 65535, ~0U>("hash_group_simd 32-bit d=65535 (2^16-1)");
    verify_hash_group_exact<uint32_t, 16 * 65537, ~0U>("hash_group_simd 32-bit d=65537 (2^16+1)");

    // --- 32-bit high divisors (NUM_GROUPS * 16 <= 2^32 - 1 -> d <= 2^28 - 1) ---
    verify_hash_group_exact<uint32_t, 16u * ((1u << 27) - 1u), ~0U>("hash_group_simd 32-bit d=2^27-1");
    verify_hash_group_exact<uint32_t, 16u * ((1u << 27) + 1u), ~0U>("hash_group_simd 32-bit d=2^27+1");
    verify_hash_group_exact<uint32_t, 16u * ((1u << 28) - 1u), ~0U>("hash_group_simd 32-bit d=2^28-1 (max 32b)");

    // --- 64-bit keys (LANES = 8): pow2 + (2^k - 1) + (2^k + 1) + large L ---
    verify_hash_group_exact<uint64_t, 8 * 3,      ~0ULL>("hash_group_simd 64-bit d=3 (2^2-1)");
    verify_hash_group_exact<uint64_t, 8 * 5,      ~0ULL>("hash_group_simd 64-bit d=5 (2^2+1)");
    verify_hash_group_exact<uint64_t, 8 * 63,     ~0ULL>("hash_group_simd 64-bit d=63 (2^6-1)");
    verify_hash_group_exact<uint64_t, 8 * 64,     ~0ULL>("hash_group_simd 64-bit d=64 (pow2)");
    verify_hash_group_exact<uint64_t, 8 * 65,     ~0ULL>("hash_group_simd 64-bit d=65 (2^6+1)");
    verify_hash_group_exact<uint64_t, 8 * 65535,  ~0ULL>("hash_group_simd 64-bit d=65535 (2^16-1)");
    verify_hash_group_exact<uint64_t, 8 * 65537,  ~0ULL>("hash_group_simd 64-bit d=65537 (2^16+1)");

    // --- 64-bit high divisors (NUM_GROUPS * 8 <= UINT32_MAX -> d <= 2^29 - 1) ---
    verify_hash_group_exact<uint64_t, 8u * ((1u << 28) - 1u), ~0ULL>("hash_group_simd 64-bit d=2^28-1");
    verify_hash_group_exact<uint64_t, 8u * ((1u << 28) + 1u), ~0ULL>("hash_group_simd 64-bit d=2^28+1");
    verify_hash_group_exact<uint64_t, 8u * ((1u << 29) - 1u), ~0ULL>("hash_group_simd 64-bit d=2^29-1 (max uint32_t cap)");
    verify_hash_group_exact<uint64_t, 8u * (1u << 28),        ~0ULL>("hash_group_simd 64-bit d=2^28 (pow2)");
}

template <IndexableKey KeyT, typename ValueT, uint32_t CAPACITY, auto EMPTY_KEY>
void run_map_suite(const char *label)
{
    using RawKey = RawKeyOf<KeyT>;
    using Map    = SimdBucketHashMap<KeyT, ValueT, CAPACITY, EMPTY_KEY>;

    constexpr RawKey RAW_EMPTY   = std::bit_cast<RawKey>(EMPTY_KEY);
    constexpr uint32_t LANES     = 64u / sizeof(RawKey);
    constexpr uint32_t ACTUAL_CAP = Map::capacity();
    constexpr uint32_t HIGH_LOAD = (ACTUAL_CAP > 4u) ? (ACTUAL_CAP - 3u) : (ACTUAL_CAP - 1u);
    
    constexpr auto hash_group_fn = &[:find_member(^^Map, "hash_group"):];

    auto make_key = [](RawKey r) -> KeyT
    {
        return std::bit_cast<KeyT>(r);
    };

    auto make_val = [](uint32_t seed) -> ValueT
    {
        if constexpr (std::is_same_v<ValueT, BigVal>)
            return BigVal{uint64_t{seed} * 0x100000003ULL, seed ^ 0xA5A5A5A5U};
        else
            return static_cast<ValueT>(seed);
    };

    auto valid_raw = [&](RawKey r) -> bool
    {
        return r != RAW_EMPTY;
    };

    Map map;
    std::unordered_map<RawKey, ValueT> ref;

    auto lookup = [&](const Map &m, KeyT k) -> std::optional<ValueT>
    {
        std::optional<ValueT> out;
        bool found = m.find(k, [&](const ValueT &v) { out = v; });
        assert(found == out.has_value());
        return out;
    };

    auto verify_invariants = [&](std::source_location loc = std::source_location::current())
    {
        assert(map.size() == ref.size());
        assert(map.empty() == ref.empty());
        assert(map.full() == (ref.size() == ACTUAL_CAP));

        const auto &keys = map.[:find_member(^^Map, "keys"):];
        std::unordered_set<RawKey> seen_keys;
        seen_keys.reserve(ref.size());

        for (uint32_t g = 0; g < ACTUAL_CAP; g += LANES)
        {
            bool seen_empty = false;
            for (uint32_t lane = 0; lane < LANES; ++lane)
            {
                RawKey rk = std::bit_cast<RawKey>(keys[g + lane]);
                if (rk == RAW_EMPTY)
                {
                    seen_empty = true;
                }
                else
                {
                    assert(!seen_empty);                  // no EMPTY_KEY hole inside a group
                    assert(seen_keys.insert(rk).second); // no duplicate key anywhere in the table
                    assert(ref.contains(rk));            // no ghost key left behind
                }
            }

            // If group `g` has an EMPTY_KEY (and table isn't full), lane 0 of `ng` cannot be overflowed from earlier
            if (seen_empty && ref.size() < ACTUAL_CAP)
            {
                uint32_t ng  = (g + LANES == ACTUAL_CAP) ? 0u : (g + LANES);
                RawKey next0 = std::bit_cast<RawKey>(keys[ng]);
                if (next0 != RAW_EMPTY)
                {
                    assert(hash_group_fn(make_key(next0)) == ng);
                }
            }
        }

        if (seen_keys.size() != ref.size())
        {
            std::println("FAIL at line {}: seen_keys={} ref.size()={}", loc.line(), seen_keys.size(), ref.size());
            assert(seen_keys.size() == ref.size());
        }

        for (const auto &[k, v] : ref)
        {
            assert(lookup(map, make_key(k)) == v);
        }
    };


    // 1. EMPTY_KEY rejection, boundary keys, const find, modify, optional insert, double-erase
    assert(!lookup(map, EMPTY_KEY).has_value());
    assert(!map.erase(EMPTY_KEY));
    assert(!map.modify(EMPTY_KEY, [](ValueT &) {}));
    if constexpr (!std::is_same_v<ValueT, BigVal>)
    {
        assert(map.insert(EMPTY_KEY, make_val(1)) == ValueT{});
    }

    RawKey k_zero = 0;
    RawKey k_one  = 1;
    if (valid_raw(k_zero))
    {
        assert(!lookup(map, make_key(k_zero)).has_value());
        map.insert(make_key(k_zero), make_val(100));
        assert(lookup(map, make_key(k_zero)) == make_val(100));

        // Duplicate insert must not overwrite or invoke factory
        bool factory_called = false;
        auto dup_res = map.insert(make_key(k_zero), [&]() -> std::optional<ValueT>
        {
            factory_called = true;
            return make_val(999);
        });
        assert(!factory_called);
        assert(dup_res == make_val(100));
        assert(lookup(map, make_key(k_zero)) == make_val(100));

        // Optional factory returning nullopt must not insert
        if (valid_raw(k_one))
        {
            auto none_res = map.insert(make_key(k_one), []() -> std::optional<ValueT>
            {
                return std::nullopt;
            });
            assert(!none_res.has_value());
            assert(!lookup(map, make_key(k_one)).has_value());
        }

        // Modify existing & missing keys
        assert(map.modify(make_key(k_zero), [&](ValueT &v) { v = make_val(250); }));
        assert(lookup(map, make_key(k_zero)) == make_val(250));
        assert(!map.modify(make_key(k_one), [&](ValueT &) {}));

        // Conditional erase returning false must keep entry
        assert(!map.erase(make_key(k_zero), [](ValueT &) -> bool { return false; }));
        assert(lookup(map, make_key(k_zero)) == make_val(250));

        // Conditional erase returning true removes entry
        ValueT erased_val{};
        assert(map.erase(make_key(k_zero), [&](ValueT &v) -> bool
        {
            erased_val = v;
            return true;
        }));
        assert(erased_val == make_val(250));
        assert(!map.erase(make_key(k_zero)));
        assert(!lookup(map, make_key(k_zero)).has_value());
    }
    verify_invariants();

    // 2. Adversarial same-group / wrap-around collision bursts (forward, reverse, middle-out erase)

    constexpr uint32_t LAST_GROUP = ACTUAL_CAP - LANES;
    std::vector<RawKey> burst_keys;
    const uint32_t target_burst = std::min<uint32_t>(HIGH_LOAD, LANES * 3u + 3u);
    for (uint64_t r = 0; burst_keys.size() < target_burst && r <= std::numeric_limits<RawKey>::max(); ++r)
    {
        RawKey rk = static_cast<RawKey>(r);
        if (!valid_raw(rk))
            continue;
        if (hash_group_fn(make_key(rk)) == LAST_GROUP)
            burst_keys.push_back(rk);
    }

    for (int order = 0; order < 3 && burst_keys.size() >= 4; ++order)
    {
        for (uint32_t i = 0; i < burst_keys.size(); ++i)
        {
            ValueT v = make_val(1000u + i);
            map.insert(make_key(burst_keys[i]), v);
            ref[burst_keys[i]] = v;
        }
        verify_invariants();

        if (order == 0) // Forward erase
        {
            for (RawKey rk : burst_keys)
            {
                assert(map.erase(make_key(rk)));
                ref.erase(rk);
                verify_invariants();
            }
        }
        else if (order == 1) // Reverse erase
        {
            for (size_t i = burst_keys.size(); i > 0; --i)
            {
                RawKey rk = burst_keys[i - 1];
                assert(map.erase(make_key(rk)));
                ref.erase(rk);
                verify_invariants();
            }
        }
        else // Middle-out erase
        {
            while (!burst_keys.empty() && !ref.empty())
            {
                std::vector<RawKey> live;
                for (const auto &[k, _] : ref)
                    live.push_back(k);
                RawKey mid = live[live.size() / 2];
                assert(map.erase(make_key(mid)));
                ref.erase(mid);
                verify_invariants();
            }
        }
    }
    // 2b. Adjacent-group overflow + erase (verifies home-group keys in next group survive backward shift)
    if constexpr (ACTUAL_CAP >= LANES * 2u)
    {
        constexpr uint32_t G0 = 0u;
        constexpr uint32_t G1 = LANES;
        std::vector<RawKey> g0_keys;
        std::vector<RawKey> g1_keys;

        for (uint64_t r = 0; (g0_keys.size() < LANES + 2u || g1_keys.size() < 2u) && r <= std::numeric_limits<RawKey>::max(); ++r)
        {
            RawKey rk = static_cast<RawKey>(r);
            if (!valid_raw(rk))
                continue;
            uint32_t hg = hash_group_fn(make_key(rk));
            if (hg == G0 && g0_keys.size() < LANES + 2u)
                g0_keys.push_back(rk);
            else if (hg == G1 && g1_keys.size() < 2u)
                g1_keys.push_back(rk);
        }

        if (g0_keys.size() == LANES + 2u && g1_keys.size() == 2u)
        {
            // Fill G0 and overflow 2 keys into G1, then insert 2 home keys into G1
            for (uint32_t i = 0; i < g0_keys.size(); ++i)
            {
                ValueT v = make_val(2000u + i);
                map.insert(make_key(g0_keys[i]), v);
                ref[g0_keys[i]] = v;
            }
            for (uint32_t i = 0; i < g1_keys.size(); ++i)
            {
                ValueT v = make_val(3000u + i);
                map.insert(make_key(g1_keys[i]), v);
                ref[g1_keys[i]] = v;
            }
            verify_invariants();

            // Erase from G0 so displaced G0 keys pull back across G1 -> G0 while G1's home keys stay in G1
            for (RawKey rk : g0_keys)
            {
                assert(map.erase(make_key(rk)));
                ref.erase(rk);
                verify_invariants();
            }
            for (RawKey rk : g1_keys)
            {
                assert(map.erase(make_key(rk)));
                ref.erase(rk);
                verify_invariants();
            }
        }
    }
    // 2c. Duplicate insert when an earlier group contains a richer slot after backward shift
    if constexpr (ACTUAL_CAP >= LANES * 3u)
    {
        constexpr uint32_t G0 = 0u;
        constexpr uint32_t G1 = LANES;
        std::vector<RawKey> g0_keys;
        std::vector<RawKey> g1_keys;

        for (uint64_t r = 0; (g0_keys.size() < LANES * 2u + 1u || g1_keys.size() < 1u) && r <= std::numeric_limits<RawKey>::max(); ++r)
        {
            RawKey rk = static_cast<RawKey>(r);
            if (!valid_raw(rk))
                continue;
            uint32_t hg = hash_group_fn(make_key(rk));
            if (hg == G0 && g0_keys.size() < LANES * 2u + 1u)
                g0_keys.push_back(rk);
            else if (hg == G1 && g1_keys.size() < 1u)
                g1_keys.push_back(rk);
        }

        if (g0_keys.size() == LANES * 2u + 1u && g1_keys.size() == 1u)
        {
            for (uint32_t i = 0; i < LANES * 2u; ++i)
            {
                map.insert(make_key(g0_keys[i]), make_val(4000u + i));
                ref[g0_keys[i]] = make_val(4000u + i);
            }
            map.insert(make_key(g1_keys[0]), make_val(5000u));
            ref[g1_keys[0]] = make_val(5000u);

            RawKey k_target = g0_keys[LANES * 2u];
            map.insert(make_key(k_target), make_val(6000u));
            ref[k_target] = make_val(6000u);

            assert(map.erase(make_key(g0_keys[LANES])));
            ref.erase(g0_keys[LANES]);
            verify_invariants();

            bool factory_called = false;
            map.insert(make_key(k_target), [&]() -> ValueT
            {
                factory_called = true;
                return make_val(9999u);
            });
            assert(!factory_called);
            verify_invariants();

            for (const auto &[k, _] : ref)
                assert(map.erase(make_key(k)));
            ref.clear();
            verify_invariants();
        }
    }

    // 3. Fill to full capacity and verify std::overflow_error
    if constexpr (sizeof(RawKey) >= 2)
    {
        std::vector<RawKey> full_keys;
        for (uint64_t r = 0; full_keys.size() <= ACTUAL_CAP && r <= std::numeric_limits<RawKey>::max(); ++r)
        {
            RawKey rk = static_cast<RawKey>(r);
            if (valid_raw(rk))
                full_keys.push_back(rk);
        }
        if (full_keys.size() > ACTUAL_CAP)
        {
            for (uint32_t i = 0; i < ACTUAL_CAP; ++i)
            {
                map.insert(make_key(full_keys[i]), make_val(i + 1u));
                ref[full_keys[i]] = make_val(i + 1u);
            }
            assert(map.full());
            verify_invariants();

            bool threw_overflow = false;
            try
            {
                map.insert(make_key(full_keys[ACTUAL_CAP]), make_val(99999u));
            }
            catch (const std::overflow_error &)
            {
                threw_overflow = true;
            }
            assert(threw_overflow);
            verify_invariants();

            for (uint32_t i = 0; i < ACTUAL_CAP; ++i)
            {
                assert(map.erase(make_key(full_keys[i])));
                ref.erase(full_keys[i]);
            }
            assert(map.empty());
            verify_invariants();
        }
    }

    // 4. 50,000-step high-load (~95% capacity) randomized differential fuzzing
    std::mt19937_64 rng(9001);
    std::vector<RawKey> pool;
    const size_t pool_target = std::min<size_t>(ACTUAL_CAP * 2u, size_t{std::numeric_limits<RawKey>::max()});
    pool.reserve(pool_target);
    for (uint64_t r = 0; pool.size() < pool_target && r <= std::numeric_limits<RawKey>::max(); ++r)
    {
        RawKey rk = (sizeof(RawKey) <= 2) ? static_cast<RawKey>(r) : static_cast<RawKey>(rng());
        if (valid_raw(rk))
            pool.push_back(rk);
    }

    for (uint32_t step = 0; step < 50000; ++step)
    {
        RawKey rk   = pool[rng() % pool.size()];
        uint32_t op = rng() % 10;

        if (op < 5)
        {
            if (ref.size() < HIGH_LOAD || ref.contains(rk))
            {
                ValueT val = make_val(static_cast<uint32_t>(rng()));
                map.insert(make_key(rk), val);
                ref.emplace(rk, val);
            }
        }
        else if (op < 7)
        {
            bool ok = map.modify(make_key(rk), [&](ValueT &v) { v = make_val(step + 777u); });
            if (auto it = ref.find(rk); it != ref.end())
            {
                assert(ok);
                it->second = make_val(step + 777u);
            }
            else
            {
                assert(!ok);
            }
        }
        else if (op < 9)
        {
            assert(map.erase(make_key(rk)) == (ref.erase(rk) > 0));
        }
        else
        {
            auto it = ref.find(rk);
            std::optional<ValueT> expected = (it == ref.end()) ? std::nullopt : std::optional<ValueT>{it->second};
            assert(lookup(map, make_key(rk)) == expected);
        }

        if ((step & 255) == 0)
            verify_invariants();
    }

    verify_invariants();
    std::println("[PASS] {}", label);
}

void test_hash_map()
{
    // Power-of-two capacities across 1B, 2B, 4B, 8B keys
    run_map_suite<uint8_t,  uint32_t, 64,  uint8_t{0xFF}>("HashMap uint8_t (1B, single-group cap 64)");
    run_map_suite<uint16_t, uint32_t, 128, uint16_t{0xFFFF}>("HashMap uint16_t (2B, pow2 cap 128)");
    run_map_suite<uint32_t, uint32_t, 512, ~0U>("HashMap uint32_t (4B, pow2 cap 512)");
    run_map_suite<uint64_t, uint64_t, 512, ~0ULL>("HashMap uint64_t (8B/8B, pow2 cap 512)");

    // Non-power-of-two capacities (exercises madd52hi reciprocal division in hash_group_simd)
    run_map_suite<uint8_t, uint32_t, 192, uint8_t{0xFF}>("HashMap uint8_t (1B, 3 groups madd52hi)");
    run_map_suite<uint16_t, uint32_t, 160, uint16_t{0xFFFF}>("HashMap uint16_t (2B, 5 groups madd52hi)");
    run_map_suite<uint32_t, uint64_t, 304, ~0U>("HashMap uint32_t/uint64_t (4B/8B, 19 groups madd52hi)");
    run_map_suite<uint64_t, uint32_t, 104, ~0ULL>("HashMap uint64_t/uint32_t (8B/4B, 13 groups madd52hi)");

    // Custom struct keys & non-SIMD struct values
    run_map_suite<Key1, uint32_t, 128, Key1{0x00}>("HashMap Key1 struct (1B, custom sentinel 0x00)");
    run_map_suite<Key2, uint32_t, 256, Key2{0xFF, 0xFF}>("HashMap Key2 struct (2B, custom sentinel)");
    run_map_suite<Key4, BigVal, 304, Key4{0xFFFF, 0xFFFF}>("HashMap Key4/BigVal (4B/12B, 19 groups)");
    run_map_suite<Key8, BigVal, 112, Key8{0xFFFFFFFF, 0xFFFFFFFF}>("HashMap Key8/BigVal (8B/12B, 13 groups)");

    // Multi-register blocks (BLOCK_REGS > 1: KeyT wider than ValueT)
    run_map_suite<uint64_t, uint32_t, 128, ~0ULL>("HashMap uint64_t/uint32_t (8B/4B, BLOCK_REGS=2)");
    run_map_suite<uint64_t, uint8_t,  128, ~0ULL>("HashMap uint64_t/uint8_t (8B/1B, BLOCK_REGS=8)");
    run_map_suite<uint32_t, uint8_t,  128, ~0U>("HashMap uint32_t/uint8_t (4B/1B, BLOCK_REGS=4)");
}