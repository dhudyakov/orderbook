#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <print>
#include <set>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "../object_pool.hpp"

namespace test_slab_ns
{

struct TestHeader
{
    uint64_t magic      = 0x534C41425F563031ULL;
    uint32_t slab_id    = 42u;
    uint32_t elem_size  = 0u;
    uint8_t  reserved[48]{};
};
static_assert(sizeof(TestHeader) == 64uz);

struct alignas(128) OverAlignedPayload
{
    uint64_t id;
    uint64_t seq;
    uint8_t  pad[112];
};
static_assert(sizeof(OverAlignedPayload) == 128uz);
static_assert(alignof(OverAlignedPayload) == 128uz);

struct NonPow2Payload
{
    uint64_t a;
    uint64_t b;
    uint64_t c;
};
static_assert(sizeof(NonPow2Payload) == 24uz);

struct NonTrivialPayload
{
    static inline size_t alive_count = 0uz;
    uint64_t a;
    uint64_t b;

    NonTrivialPayload(uint64_t x, uint64_t y) noexcept : a(x), b(y)
    {
        ++alive_count;
    }

    NonTrivialPayload(const NonTrivialPayload &)            = delete;
    NonTrivialPayload &operator=(const NonTrivialPayload &) = delete;

    ~NonTrivialPayload() noexcept
    {
        --alive_count;
    }
};

template <typename SlabT>
struct AlignedSlabDeleter
{
    void operator()(SlabT *p) const noexcept
    {
        if (p)
        {
            p->~SlabT();
            std::free(p);
        }
    }
};

template <typename SlabT>
using SlabPtr = std::unique_ptr<SlabT, AlignedSlabDeleter<SlabT>>;

template <typename SlabT>
SlabPtr<SlabT> make_slab()
{
    void *mem = std::aligned_alloc(alignof(SlabT), sizeof(SlabT));
    if (!mem)
        throw std::bad_alloc{};
    return SlabPtr<SlabT>(new (mem) SlabT());
}

void test_cache_line_mask()
{
    CacheLineMask m{};
    assert(m.is_full());
    assert(m.free_count() == 0uz);

    m.set_bit(0u);
    m.set_bit(63u);
    m.set_bit(64u);
    m.set_bit(511u);

    assert(!m.is_full());
    assert(m.free_count() == 4uz);

    auto [b0, full0] = m.allocate_bit();
    assert(b0 == 0u && !full0);

    auto [b1, full1] = m.allocate_bit();
    assert(b1 == 63u && !full1);

    auto [b2, full2] = m.allocate_bit();
    assert(b2 == 64u && !full2);

    auto [b3, full3] = m.allocate_bit();
    assert(b3 == 511u && full3);

    assert(m.is_full());

    assert(m.free_bit(300u) == true);
    assert(!m.is_full());
    assert(m.free_count() == 1uz);

    assert(m.free_bit(128u) == false);
    assert(m.free_count() == 2uz);

    std::println("[PASS] test_cache_line_mask (512 bits, cross-lane transitions)");
}

template <typename HeaderT, typename T, size_t SLAB_SIZE>
void test_slab_lifecycle(std::string_view label)
{
    using SlabT = Slab<HeaderT, T, SLAB_SIZE>;
    auto slab   = make_slab<SlabT>();

    assert(slab->empty());
    assert(!slab->full());
    assert(slab->size() == 0uz);

    std::vector<uint32_t> indices;
    indices.reserve(SlabT::SLOT_COUNT);

    for (size_t i = 0uz; i < SlabT::SLOT_COUNT; ++i)
    {
        uint32_t idx = slab->allocate();
        assert(idx < SlabT::SLOT_COUNT);
        assert(!slab->empty());

        T *elem = &(*slab)[idx];
        assert(reinterpret_cast<uintptr_t>(elem) % alignof(T) == 0uz);

        std::memset(elem, static_cast<int>((i & 0xFFuz) | 1uz), sizeof(T));
        indices.push_back(idx);
    }

    assert(slab->full());
    assert(slab->size() == SlabT::SLOT_COUNT);

    bool threw = false;
    try
    {
        [[maybe_unused]] uint32_t overflow = slab->allocate();
    }
    catch (const std::bad_alloc &)
    {
        threw = true;
    }
    assert(threw);

    for (size_t i = 0uz; i < SlabT::SLOT_COUNT; ++i)
    {
        uint8_t expected  = static_cast<uint8_t>((i & 0xFFuz) | 1uz);
        const auto *bytes = reinterpret_cast<const uint8_t *>(&(*slab)[indices[i]]);
        for (size_t b = 0uz; b < sizeof(T); ++b)
            assert(bytes[b] == expected);
    }

    std::set<uint32_t> live_indices(indices.begin(), indices.end());
    std::set<const T *> live_ptrs;
    for (uint32_t idx : live_indices)
        live_ptrs.insert(&(*slab)[idx]);

    size_t freed = 0uz;
    for (size_t i = 0uz; i < SlabT::SLOT_COUNT; i += 3uz)
    {
        uint32_t idx = indices[i];
        live_ptrs.erase(&(*slab)[idx]);
        live_indices.erase(idx);

        bool was_full = slab->deallocate(idx);
        assert(was_full == (freed == 0uz));
        ++freed;
    }

    assert(!slab->full());
    assert(!slab->empty());
    assert(slab->size() == SlabT::SLOT_COUNT - freed);

    std::set<const T *> visited;
    slab->for_each_allocated([&](const T &elem)
    {
        visited.insert(&elem);
    });
    assert(visited == live_ptrs);

    for (size_t i = 0uz; i < freed; ++i)
    {
        uint32_t idx = slab->allocate();
        assert(idx < SlabT::SLOT_COUNT);
        auto [_, inserted] = live_indices.insert(idx);
        assert(inserted);
    }

    assert(slab->full());
    assert(slab->size() == SlabT::SLOT_COUNT);

    for (size_t i = SlabT::SLOT_COUNT; i > 0uz; --i)
    {
        uint32_t idx = indices[i - 1uz];
        bool was_full = slab->deallocate(idx);
        assert(was_full == (i == SlabT::SLOT_COUNT));
    }

    assert(slab->size() == 0uz);
    assert(slab->empty());
    assert(!slab->full());

    std::println("[PASS] test_slab_lifecycle<{}>: slab={}B, slots={}, slot_bits={}, tier1_lines={}, storage_offset={}",
                 label, SLAB_SIZE, SlabT::SLOT_COUNT, SlabT::SLOT_BITS, SlabT::TIER1_LINES, SlabT::OFFSETS[3]);
}

void test_header_and_const_iteration()
{
    using SlabT = Slab<TestHeader, uint64_t, 16 * 1024>;
    auto slab   = make_slab<SlabT>();

    slab->header.slab_id   = 777u;
    slab->header.elem_size = sizeof(uint64_t);

    uint32_t idx_a = slab->allocate(100ULL);
    uint32_t idx_b = slab->allocate(200ULL);

    const SlabT &cslab = *slab;
    uint64_t sum = 0ULL;
    cslab.for_each_allocated([&](const uint64_t &v)
    {
        sum += v;
    });
    assert(sum == 300ULL);

    slab->deallocate(idx_a);
    slab->deallocate(idx_b);
    assert(slab->empty());

    std::println("[PASS] test_header_and_const_iteration (slab_id={}, sum={})", slab->header.slab_id, sum);
}

void test_nontrivial_construction_destruction()
{
    using SlabT = Slab<TestHeader, NonTrivialPayload, 16 * 1024>;
    auto slab   = make_slab<SlabT>();

    assert(NonTrivialPayload::alive_count == 0uz);

    std::vector<uint32_t> idxs;
    for (uint64_t i = 0ULL; i < 64ULL; ++i)
        idxs.push_back(slab->allocate(i, i * 10ULL));

    assert(NonTrivialPayload::alive_count == 64uz);
    assert(slab->size() == 64uz);

    for (uint64_t i = 0ULL; i < 64ULL; ++i)
    {
        const auto &item = (*slab)[idxs[i]];
        assert(item.a == i && item.b == i * 10ULL);
    }

    for (uint32_t idx : idxs)
        slab->deallocate(idx);

    assert(NonTrivialPayload::alive_count == 0uz);
    assert(slab->empty());

    std::println("[PASS] test_nontrivial_construction_destruction (alive_count=0)");
}


inline void test_order_pool_suite()
{
    static uint32_t live_instances = 0;
    struct TrackedPoolMeta
    {
        uint64_t order_id;

        explicit TrackedPoolMeta(uint64_t id) : order_id(id) { ++live_instances; }
        ~TrackedPoolMeta() { --live_instances; }
    };

    // 1. Sequential allocation & 64-slot block rollover
    {
        BlockPool<256, 64, uint32_t, uint64_t> pool;
        uint32_t prev = pool.INVALID_IDX;

        for (uint32_t i = 0; i < 150; ++i)
        {
            uint32_t idx = pool.allocate(prev, 100 + i, 1000ULL + i);
            assert(idx == i);
            assert(pool.is_live(idx));
            prev = idx;
        }

        const auto &cpool = pool;
        for (uint32_t i = 0; i < 150; ++i)
        {
            assert(cpool.get<0>(i) == 100 + i);
            assert(cpool.get<1>(i) == 1000ULL + i);
        }
    }

    // 2. Two interleaved levels stay isolated in separate blocks & recycle freed blocks
    {
        BlockPool<128, 64, uint32_t, uint64_t> pool;
        uint32_t prev_a = pool.INVALID_IDX;
        uint32_t prev_b = pool.INVALID_IDX;

        for (uint32_t i = 0; i < 64; ++i)
        {
            prev_a = pool.allocate(prev_a, 10 + i, 2000ULL + i);
            prev_b = pool.allocate(prev_b, 20 + i, 3000ULL + i);
            assert(prev_a == i);
            assert(prev_b == 64 + i);
        }

        for (uint32_t i = 64; i > 0; --i)
        {
            uint32_t idx = i - 1;
            pool.deallocate(idx);
            assert(!pool.is_live(idx));
        }

        for (uint32_t i = 64; i < 128; ++i)
        {
            assert(pool.is_live(i));
            assert(pool.get<0>(i) == 20 + (i - 64));
            assert(pool.get<1>(i) == 3000ULL + (i - 64));
        }

        uint32_t prev_c = pool.INVALID_IDX;
        for (uint32_t i = 0; i < 64; ++i)
        {
            prev_c = pool.allocate(prev_c, 30 + i, 4000ULL + i);
            assert(prev_c == i);
            assert(pool.get<0>(prev_c) == 30 + i);
            assert(pool.get<1>(prev_c) == 4000ULL + i);
        }
    }

    // 3. Non-trivial destructor runs only for live elements on deallocate and ~BlockPool()
    assert(live_instances == 0);
    {
        BlockPool<256, 64, uint32_t, TrackedPoolMeta> pool;
        uint32_t prev = pool.INVALID_IDX;

        for (uint32_t i = 0; i < 100; ++i)
            prev = pool.allocate(prev, i + 1, 5000ULL + i);
        assert(live_instances == 100);

        for (uint32_t i = 0; i < 40; ++i)
            pool.deallocate(i * 2);
        assert(live_instances == 60);
    }
    assert(live_instances == 0);

    std::println("[PASS] OrderPool suite");
}

} // namespace test_slab_ns

inline void test_slab()
{
    using namespace test_slab_ns;
    test_cache_line_mask();
    test_header_and_const_iteration();
    test_nontrivial_construction_destruction();

    struct Empty {};
    test_slab_lifecycle<TestHeader, uint64_t, 4096>("TestHeader, uint64_t, 4KB");
    test_slab_lifecycle<Empty, uint8_t, 256 * 1024>("empty_hdr, uint8_t, 256KB");
    test_slab_lifecycle<TestHeader, uint64_t, 256 * 1024>("TestHeader, uint64_t, 256KB");
    test_slab_lifecycle<TestHeader, NonPow2Payload, 64 * 1024>("TestHeader, 24B, 64KB");
    test_slab_lifecycle<TestHeader, OverAlignedPayload, 256 * 1024>("TestHeader, align128, 256KB");
}
