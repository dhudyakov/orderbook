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
    assert(m.first_avail() == 512u);
    assert(m.free_count() == 0uz);

    m.set_bit(0u);
    m.set_bit(63u);
    m.set_bit(64u);
    m.set_bit(511u);

    assert(!m.is_full());
    assert(m.free_count() == 4uz);
    assert(m.first_avail() == 0u);

    auto [b0, full0] = m.allocate_bit_unchecked();
    assert(b0 == 0u && !full0);

    auto [b1, full1] = m.allocate_bit_unchecked();
    assert(b1 == 63u && !full1);

    auto [b2, full2] = m.allocate_bit_unchecked();
    assert(b2 == 64u && !full2);

    auto [b3, full3] = m.allocate_bit_unchecked();
    assert(b3 == 511u && full3);

    assert(m.is_full());
    assert(m.first_avail() == 512u);

    assert(m.free_bit(300u) == true);
    assert(!m.is_full());
    assert(m.free_count() == 1uz);

    assert(m.free_bit(128u) == false);
    assert(m.free_count() == 2uz);
    assert(m.first_avail() == 128u);

    std::println("[PASS] test_cache_line_mask (512 bits, cross-lane transitions)");
}

template <typename HeaderT, typename T, size_t SLAB_SIZE>
void test_slab_lifecycle(std::string_view label)
{
    using SlabT = Slab<HeaderT, T, SLAB_SIZE>;
    auto slab   = make_slab<SlabT>();

    assert(!slab->full());
    assert(slab->size() == 0uz);

    std::vector<uint32_t> indices;
    indices.reserve(SlabT::SLOT_COUNT);

    for (size_t i = 0uz; i < SlabT::SLOT_COUNT; ++i)
    {
        uint32_t idx = slab->allocate();
        assert(idx < SlabT::SLOT_COUNT);

        T *elem = std::construct_at(&(*slab)[idx]);
        assert(reinterpret_cast<uintptr_t>(elem) % alignof(T) == 0uz);
        assert(SlabT::from_element(elem) == slab.get());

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

        std::destroy_at(&(*slab)[idx]);
        bool was_full = slab->deallocate(idx);
        assert(was_full == (freed == 0uz));
        ++freed;
    }

    assert(!slab->full());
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
        std::construct_at(&(*slab)[idx]);
    }

    assert(slab->full());
    assert(slab->size() == SlabT::SLOT_COUNT);

    for (size_t i = SlabT::SLOT_COUNT; i > 0uz; --i)
    {
        uint32_t idx = indices[i - 1uz];
        std::destroy_at(&(*slab)[idx]);
        bool was_full = slab->deallocate(idx);
        assert(was_full == (i == SlabT::SLOT_COUNT));
    }

    assert(slab->size() == 0uz);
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

    uint32_t idx_a = slab->allocate();
    uint32_t idx_b = slab->allocate();
    std::construct_at(&(*slab)[idx_a], 100ULL);
    std::construct_at(&(*slab)[idx_b], 200ULL);

    assert(SlabT::from_element(&(*slab)[idx_a])->header.slab_id == 777u);
    assert(SlabT::from_element(&(*slab)[idx_b])->header.magic   == 0x534C41425F563031ULL);

    const SlabT &cslab = *slab;
    uint64_t sum = 0ULL;
    cslab.for_each_allocated([&](const uint64_t &v)
    {
        sum += v;
    });
    assert(sum == 300ULL);

    std::destroy_at(&(*slab)[idx_a]);
    std::destroy_at(&(*slab)[idx_b]);
    slab->deallocate(idx_a);
    slab->deallocate(idx_b);

    std::println("[PASS] test_header_and_const_iteration (slab_id={}, sum={})", slab->header.slab_id, sum);
}

void test_slab()
{
    test_cache_line_mask();
    test_header_and_const_iteration();

    struct Empty {};
    test_slab_lifecycle<Empty, uint8_t, 256 * 1024>("empty_hdr, uint8_t, 256KB");
    test_slab_lifecycle<TestHeader, uint64_t, 256 * 1024>("TestHeader, uint64_t, 256KB");
    test_slab_lifecycle<TestHeader, NonPow2Payload, 64 * 1024>("TestHeader, 24B, 64KB");
    test_slab_lifecycle<TestHeader, OverAlignedPayload, 256 * 1024>("TestHeader, align128, 256KB");
}


