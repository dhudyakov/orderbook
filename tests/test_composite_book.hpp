#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <print>
#include <random>
#include <ranges>
#include <utility>
#include <vector>
#include "../composite_book.hpp"

template <uint32_t TOP_SIZE, typename Compare, typename... Specs>
void test_composite_random_suite(const char *label)
{
    using CB = CompositeBook<TOP_SIZE, 256, Compare, Specs...>;
    using PriceT = typename CB::PriceT;
    using QtyT = typename CB::QtyT;
    constexpr uint32_t N = CB::NUM_VENUES;

    CB cb;
    assert(cb.merge_top().is_empty());

    std::array<std::map<uint64_t, QtyT, Compare>, N> venue_refs{};
    std::mt19937_64 rng(4242);

    auto verify = [&]()
    {
        std::map<PriceT, std::pair<QtyT, uint64_t>, Compare> expected;
        for (uint32_t v = 0; v < N; ++v)
        {
            uint32_t taken = 0;
            for (const auto &[raw_p, qty] : venue_refs[v])
            {
                if (taken++ == TOP_SIZE)
                    break;
                PriceT scaled_p = static_cast<PriceT>(raw_p) * CB::MULTIPLIERS[v];
                auto &[exp_qty, exp_mask] = expected[scaled_p];
                uint64_t sum = uint64_t{exp_qty} + qty;
                exp_qty = static_cast<QtyT>(std::min<uint64_t>(sum, std::numeric_limits<QtyT>::max()));
                exp_mask |= (1ULL << v);
            }
        }

        auto got = cb.merge_top();
        uint32_t exp_cnt = std::min<uint32_t>(static_cast<uint32_t>(expected.size()), TOP_SIZE);
        assert(got.count() == exp_cnt);

        auto it = expected.begin();
        for (uint32_t i = 0; i < exp_cnt; ++i, ++it)
        {
            assert(got.template get<0>(i) == it->first);
            assert(got.template get<1>(i) == it->second.first);
            assert(got.template get<2>(i) == it->second.second);
        }
    };

    for (uint32_t step = 0; step < 1500; ++step)
    {
        uint32_t v = static_cast<uint32_t>(rng() % N);
        uint64_t tick_step = 50 + (rng() % 120);
        QtyT qty = static_cast<QtyT>(1 + (rng() % 500));

        template for (constexpr uint32_t V : std::views::iota(0U, N))
        {
            if (V == v)
            {
                using RawPriceT = typename Specs...[V]::Price;
                RawPriceT raw_p = static_cast<RawPriceT>(tick_step * Specs...[V]::tick_size);
                auto &ref = venue_refs[V];

                if (step % 5 == 0 && !ref.empty())
                {
                    auto it = ref.begin();
                    std::advance(it, rng() % ref.size());
                    RawPriceT del_p = static_cast<RawPriceT>(it->first);
                    cb.template remove<V>(del_p);
                    ref.erase(it);
                }
                else if (step % 3 == 0)
                {
                    cb.template insert_or_update<V>(raw_p, [&](QtyT &cur) { cur += qty; });
                    ref[raw_p] += qty;
                }
                else if (ref.contains(raw_p))
                {
                    cb.template update<V>(raw_p, [&](QtyT &cur) { cur = qty; });
                    ref[raw_p] = qty;
                }
                else
                {
                    cb.template insert<V>(raw_p, qty);
                    ref[raw_p] = qty;
                }
            }
        }

        verify();
    }

    template for (constexpr uint32_t V : std::views::iota(0U, N))
    {
        std::vector<uint64_t> prices;
        for (const auto &[p, _] : venue_refs[V])
            prices.push_back(p);
        for (uint64_t p : prices)
        {
            using RawPriceT = typename Specs...[V]::Price;
            cb.template remove<V>(static_cast<RawPriceT>(p));
            venue_refs[V].erase(p);
            verify();
        }
    }

    assert(cb.merge_top().is_empty());
    std::println("[PASS] {}", label);
}

inline void test_composite_edge_cases()
{
    using MixedCB = CompositeBook<
        16,
        126,
        std::less<void>,
        VenueSpec<uint32_t, 100U>,
        VenueSpec<uint32_t, 10'000U>,
        VenueSpec<uint64_t, 10'000'000ULL>>;


    static_assert(std::same_as<typename MixedCB::PriceT, uint64_t>);
    static_assert(MixedCB::TICK_SIZE == 10'000'000ULL);
    static_assert(MixedCB::MULTIPLIERS[0] == 100'000ULL);
    static_assert(MixedCB::MULTIPLIERS[1] == 1'000ULL);
    static_assert(MixedCB::MULTIPLIERS[2] == 1ULL);

    MixedCB mixed;
    mixed.insert<0>(10'000U, std::numeric_limits<uint32_t>::max() - 10U);
    mixed.insert<1>(1'000'000U, 50U);
    mixed.insert<2>(1'010'000'000ULL, 200U);

    auto top = mixed.merge_top();
    assert(top.count() == 2);
    assert(top.template get<0>(0) == 1'000'000'000ULL);
    assert(top.template get<1>(0) == std::numeric_limits<uint32_t>::max());
    assert(top.template get<2>(0) == 0b011ULL);
    assert(top.template get<0>(1) == 1'010'000'000ULL);
    assert(top.template get<1>(1) == 200U);
    assert(top.template get<2>(1) == 0b100ULL);

    using NarrowCB = CompositeBook<
        16,
        128,
        std::greater<void>,
        VenueSpec<uint32_t, 100>,
        VenueSpec<uint32_t, 100>>;


    static_assert(std::same_as<typename NarrowCB::PriceT, uint32_t>);
    static_assert(NarrowCB::MULTIPLIERS[0] == 1U);
    static_assert(NarrowCB::MULTIPLIERS[1] == 1U);

    NarrowCB narrow;
    narrow.insert<0>(50'000U, 100U);
    narrow.insert<1>(50'100U, 250U);
    auto ntop = narrow.merge_top();
    assert(ntop.count() == 2);
    assert(ntop.template get<0>(0) == 50'100U);
    assert(ntop.template get<1>(0) == 250U);
    assert(ntop.template get<2>(0) == 0b10ULL);
    assert(ntop.template get<0>(1) == 50'000U);
    assert(ntop.template get<1>(1) == 100U);
    assert(ntop.template get<2>(1) == 0b01ULL);

    std::println("[PASS] CompositeBook edge cases");
}

inline void test_composite_book()
{
    test_composite_edge_cases();

    test_composite_random_suite<
        8,
        std::less<>,
        VenueSpec<uint32_t, 100>,
        VenueSpec<uint32_t, 10'000>,
        VenueSpec<uint64_t, 10'000'000ULL>>(
        "CompositeBook mixed 32/64 ask");

    test_composite_random_suite<
        8,
        std::greater<>,
        VenueSpec<uint32_t, 100>,
        VenueSpec<uint32_t, 10'000>,
        VenueSpec<uint64_t, 10'000'000ULL>>(
        "CompositeBook mixed 32/64 bid");

    test_composite_random_suite<
        6,
        std::less<>,
        VenueSpec<uint32_t, 100>,
        VenueSpec<uint32_t, 100>,
        VenueSpec<uint32_t, 100>>(
        "CompositeBook u32 narrow ask");

    test_composite_random_suite<
        6,
        std::less<>,
        VenueSpec<uint32_t, 100>,
        VenueSpec<uint64_t, 100ULL>,
        VenueSpec<uint32_t, 100>,
        VenueSpec<uint64_t, 100ULL>,
        VenueSpec<uint32_t, 100>,
        VenueSpec<uint64_t, 100ULL>,
        VenueSpec<uint32_t, 100>,
        VenueSpec<uint64_t, 100ULL>,
        VenueSpec<uint32_t, 100>,
        VenueSpec<uint64_t, 100ULL>>(
        "CompositeBook 10-venue multi-chunk ask");
}
