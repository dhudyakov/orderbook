#pragma once

#include <bit>
#include <memory>
#include <cstddef>
#include <functional>
#include <type_traits>
#include <utility>
#include <tuple>
#include <ranges>
#include <algorithm>
#include "avx512_ops.hpp"

template <typename ElemT, uint32_t CAPACITY, size_t ColIdx = 0>
struct PoolColumn
{
    alignas(std::max(alignof(ElemT), alignof(uint32_t))) std::byte storage[CAPACITY * sizeof(ElemT)];

    void construct(uint32_t idx, auto &&...args)
    {
        [[assume(idx < CAPACITY)]];
        std::construct_at(
            static_cast<ElemT *>(static_cast<void *>(storage + idx * sizeof(ElemT))),
            std::forward<decltype(args)>(args)...
        );
    }

    void destroy(uint32_t idx)
    {
        [[assume(idx < CAPACITY)]];
        if constexpr (!std::is_trivially_destructible_v<ElemT>)
        {
            std::destroy_at(
                static_cast<ElemT *>(static_cast<void *>(storage + idx * sizeof(ElemT)))
            );
        }
    }

    auto &&get(this auto &&self, uint32_t idx)
    {
        [[assume(idx < CAPACITY)]];
        return std::forward_like<decltype(self)>(
            *static_cast<ElemT *>(static_cast<void *>(const_cast<std::byte *>(self.storage + idx * sizeof(ElemT))))
        );
    }

    void construct_free(uint32_t idx, uint32_t next)
    {
        [[assume(idx < CAPACITY)]];
        std::construct_at(
            static_cast<uint32_t *>(static_cast<void *>(storage + idx * sizeof(ElemT))),
            next
        );
    }

    uint32_t read_free(uint32_t idx)
    {
        [[assume(idx < CAPACITY)]];
        return *static_cast<uint32_t *>(static_cast<void *>(storage + idx * sizeof(ElemT)));
    }
};

template <uint32_t NUM_BLOCKS, uint32_t BLOCK_STRIDE>
struct BlockFreeList
{
    uint32_t free = 0;

    void init(auto &col0)
    {
        for (uint32_t b = 0; b < NUM_BLOCKS; ++b)
        {
            col0.construct_free(b * BLOCK_STRIDE, b + 1);
        }
    }

    uint32_t alloc_block(auto &col0)
    {
        uint32_t b = free;
        [[assume(b <= NUM_BLOCKS)]];
        if (b < NUM_BLOCKS) [[likely]]
        {
            uint32_t next = col0.read_free(b * BLOCK_STRIDE);
            [[assume(next <= NUM_BLOCKS)]];
            free = next;
            return b;
        }
        [] [[noreturn, gnu::cold, gnu::noinline]] ()
        {
            throw std::bad_alloc{};
        }();
    }

    void free_block(auto &col0, uint32_t b)
    {
        [[assume(b < NUM_BLOCKS && free <= NUM_BLOCKS)]];
        col0.construct_free(b * BLOCK_STRIDE, std::exchange(free, b));
    }
};

template <typename T, uint32_t CAPACITY>
    requires (sizeof(T) >= sizeof(uint32_t) && CAPACITY >= 1)
class ObjectPool
{
private:
    PoolColumn<T, CAPACITY>    col;
    BlockFreeList<CAPACITY, 1> free_list;

public:
    using value_type = T;

    ObjectPool()
    {
        free_list.init(col);
    }

    ObjectPool(const ObjectPool &) = delete;
    ObjectPool &operator=(const ObjectPool &) = delete;

    auto &&operator[](this auto &&self, uint32_t idx) noexcept
    {
        [[assume(idx < CAPACITY)]];
        return std::forward_like<decltype(self)>(self.col.get(idx));
    }

    static constexpr size_t max_size() noexcept
    {
        return CAPACITY;
    }

    template <typename... Args>
        requires std::constructible_from<T, Args...>
    uint32_t allocate(Args &&...args)
    {
        uint32_t idx = free_list.alloc_block(col);
        [[assume(idx < CAPACITY)]];
        col.construct(idx, std::forward<Args>(args)...);
        return idx;
    }

    void deallocate(uint32_t idx)
    {
        [[assume(idx < CAPACITY)]];
        col.destroy(idx);
        free_list.free_block(col, idx);
    }
};

template <typename IndexSeq, uint32_t CAPACITY, typename... ElemTs>
struct PoolStorage;

template <size_t... Is, uint32_t CAPACITY, typename... ElemTs>
struct PoolStorage<std::index_sequence<Is...>, CAPACITY, ElemTs...>: PoolColumn<ElemTs, CAPACITY, Is>...
{};

template <uint32_t CAPACITY, uint32_t BLOCK_SIZE, typename... ElemTs>
    requires (sizeof...(ElemTs) > 0 &&
              BLOCK_SIZE >= 8 && BLOCK_SIZE <= 64 && (BLOCK_SIZE & (BLOCK_SIZE - 1)) == 0 &&
              CAPACITY > 0 && (CAPACITY % BLOCK_SIZE == 0) &&
              BLOCK_SIZE * sizeof(ElemTs...[0]) >= sizeof(uint32_t))
class BlockPool
{
public:
    static constexpr uint32_t NUM_BLOCKS  = CAPACITY / BLOCK_SIZE;
    static constexpr uint32_t INVALID_IDX = UINT32_MAX;

private:
    using MaskT = std::tuple_element_t<
        std::countr_zero(BLOCK_SIZE / 8),
        std::tuple<uint8_t, uint16_t, uint32_t, uint64_t>>;


    PoolStorage<std::make_index_sequence<sizeof...(ElemTs)>, CAPACITY, ElemTs...> storage;
    BlockFreeList<NUM_BLOCKS, BLOCK_SIZE> free_list;
    MaskT live_mask_[NUM_BLOCKS]{};

    template <size_t Col>
    auto &&column(this auto &&self)
    {
        using ColT = PoolColumn<ElemTs...[Col], CAPACITY, Col>;
        return static_cast<decltype(std::forward_like<decltype(self)>(std::declval<ColT &>()))>(self.storage);
    }

    void destroy_row(uint32_t idx)
    {
        [[assume(idx < CAPACITY && is_live(idx))]];
        template for (constexpr size_t I : std::views::iota(0uz, sizeof...(ElemTs)))
        {
            column<I>().destroy(idx);
        }
    }

public:
    BlockPool()
    {
        free_list.init(column<0>());
    }

    BlockPool(const BlockPool &) = delete;
    BlockPool &operator=(const BlockPool &) = delete;

    ~BlockPool()
        requires (std::is_trivially_destructible_v<ElemTs> && ...) = default;

    ~BlockPool()
        requires (!(std::is_trivially_destructible_v<ElemTs> && ...))
    {
        for (uint32_t b = 0; b < NUM_BLOCKS; ++b)
        {
            for (uint32_t slot : BitRange{live_mask_[b]})
            {
                destroy_row(b * BLOCK_SIZE + slot);
            }
        }
    }
    uint32_t allocate(uint32_t prev_idx, auto &&...vals)
        requires (sizeof...(vals) == sizeof...(ElemTs))
    {
        [[assume(prev_idx == INVALID_IDX || (prev_idx < CAPACITY && is_live(prev_idx)))]];
        uint32_t idx = (prev_idx == INVALID_IDX || (prev_idx % BLOCK_SIZE) == BLOCK_SIZE - 1)
            ? (free_list.alloc_block(column<0>()) * BLOCK_SIZE)
            : (prev_idx + 1);

        [[assume(idx < CAPACITY && !is_live(idx))]];
        live_mask_[idx / BLOCK_SIZE] |= MaskT{1} << (idx % BLOCK_SIZE);

        template for (constexpr size_t I : std::views::iota(0uz, sizeof...(ElemTs)))
        {
            column<I>().construct(idx, std::forward<decltype(vals...[I])>(vals...[I]));
        }
        return idx;
    }

    void deallocate(uint32_t idx)
    {
        [[assume(idx < CAPACITY && is_live(idx))]];
        destroy_row(idx);

        uint32_t b = idx / BLOCK_SIZE;
        live_mask_[b] &= ~(MaskT{1} << (idx % BLOCK_SIZE));

        if (live_mask_[b] == 0)
        {
            free_list.free_block(column<0>(), b);
        }
    }

    template <size_t Col = 0>
    auto &&get(this auto &&self, uint32_t idx)
    {
        [[assume(idx < CAPACITY && self.is_live(idx))]];
        return self.template column<Col>().get(idx);
    }

    bool is_live(uint32_t idx) const
    {
        [[assume(idx < CAPACITY)]];
        return (live_mask_[idx / BLOCK_SIZE] & (MaskT{1} << (idx % BLOCK_SIZE))) != 0;
    }

};

struct CacheLineMask
{
    using Tr = RegTraits<uint64_t>;

    __m512i reg;

    uint8_t avail_lanes() const noexcept
    {
        return static_cast<uint8_t>(Tr::cmpne(reg, Tr::zero()));
    }

    bool is_full() const noexcept
    {
        return avail_lanes() == 0;
    }

    auto allocate_bit() noexcept
    {
        struct Result { uint32_t bit; bool last; };
        uint8_t avail = avail_lanes();
        [[assume(avail != 0)]];

        uint32_t lane = std::countr_zero(avail);
        [[assume(lane < 8u)]];
        uint64_t w = Tr::get_lane(reg, lane);
        [[assume(w != 0ULL)]];

        uint32_t bit    = std::countr_zero(w);
        uint64_t w_next = w & (w - 1ULL);
        reg = Tr::set_lane(reg, lane, w_next);

        bool last = ((w_next | static_cast<uint64_t>(avail & (avail - 1u))) == 0ULL);
        return Result{lane * 64u + bit, last};
    }

    void clear_bit(uint32_t bit) noexcept
    {
        [[assume(bit < 512u)]];
        uint32_t lane = bit / 64u;
        uint32_t sub  = bit % 64u;
        reg = Tr::set_lane(reg, lane, _mm512_andnot_si512(Tr::set(1ULL << sub), reg));
    }

    bool free_bit(uint32_t bit) noexcept
    {
        [[assume(bit < 512u)]];
        uint32_t lane = bit / 64u;
        uint32_t sub  = bit % 64u;
        bool was_full = is_full();
        reg = Tr::set_lane(reg, lane, _mm512_or_si512(reg, Tr::set(1ULL << sub)));
        return was_full;
    }

    void set_bit(uint32_t bit) noexcept
    {
        [[assume(bit < 512u)]];
        uint32_t lane = bit / 64u;
        uint32_t sub  = bit % 64u;
        reg = Tr::set_lane(reg, lane, _mm512_or_si512(reg, Tr::set(1ULL << sub)));
    }

    __m512i free_counts() const noexcept
    {
        return _mm512_popcnt_epi64(reg);
    }

    size_t free_count() const noexcept
    {
        return static_cast<size_t>(Tr::reduce_add(free_counts()));
    }

};

template <typename HeaderT, typename T, size_t SLAB_SIZE>
    requires (std::has_single_bit(SLAB_SIZE) &&
              SLAB_SIZE >= 4096uz &&
              SLAB_SIZE <= (1uz << 28) &&
              SLAB_SIZE >= alignof(T))
class Slab
{
public:
    template <size_t N>
    struct AlignedStorage
    {
        alignas(T) std::byte data[N * sizeof(T)];
    };

    template <size_t N>
    using LayoutTuple = StructTuple<
        HeaderT,
        CacheLineMask,
        CacheLineMask[align_up(N, 512uz) / 512uz],
        AlignedStorage<N>
    >;

    static constexpr size_t SLOT_COUNT = []() consteval -> size_t
    {
        constexpr size_t MAX_N = std::min(SLAB_SIZE / sizeof(T), 512uz * 512uz);
        constexpr size_t MAX_L = align_up(MAX_N, 512uz) / 512uz;

        template for (constexpr size_t i : std::views::iota(0uz, MAX_L))
        {
            constexpr size_t L  = MAX_L - i;
            constexpr size_t lo = (L - 1uz) * 512uz + 1uz;
            constexpr size_t hi = std::min(L * 512uz, MAX_N);

            if constexpr (sizeof(LayoutTuple<lo>) <= SLAB_SIZE)
            {
                for (size_t n = hi; n >= lo; --n)
                {
                    if (LayoutTuple<lo>::OFFSETS[3] + n * sizeof(T) <= SLAB_SIZE)
                        return n;
                }
            }
        }
        return 0uz;
    }();
    static_assert(SLOT_COUNT > 0uz);

    static constexpr uint32_t SLOT_BITS   = std::bit_width(SLOT_COUNT - 1uz);
    static constexpr size_t   TIER1_LINES = (SLOT_COUNT + 511uz) / 512uz;
    static constexpr auto     OFFSETS     = LayoutTuple<SLOT_COUNT>::OFFSETS;

    static consteval std::array<uint64_t, 8uz> make_prefix_words(size_t count) noexcept
    {
        std::array<uint64_t, 8uz> w{};
        size_t full_words = count / 64uz;
        size_t rem_bits   = count % 64uz;

        for (size_t i = 0uz; i < full_words; ++i)
            w[i] = ~0ULL;

        if (full_words < 8uz && rem_bits != 0uz)
            w[full_words] = (1ULL << rem_bits) - 1ULL;

        return w;
    }    
    alignas(64) static constexpr auto LAST_LINE_PAD = []() consteval
    {
        constexpr size_t rem = SLOT_COUNT % 512uz;
        auto w = make_prefix_words(rem == 0uz ? 512uz : rem);
        for (auto &x : w)
            x = ~x;
        return w;
    }();

    HeaderT header{};
    CacheLineMask tier2;
    CacheLineMask tier1[TIER1_LINES];
    AlignedStorage<SLOT_COUNT> storage;

public:
    Slab() noexcept
    {
        static_assert(offsetof(Slab, tier2)   == OFFSETS[1]);
        static_assert(offsetof(Slab, tier1)   == OFFSETS[2]);
        static_assert(offsetof(Slab, storage) == OFFSETS[3]);
        static_assert(sizeof(Slab)            <= SLAB_SIZE);

        using Tr = CacheLineMask::Tr;

        tier2.reg = std::apply([](auto... x) noexcept { return Tr::set(x...); }, make_prefix_words(TIER1_LINES));

        constexpr size_t full_lines = SLOT_COUNT / 512uz;
        for (size_t line = 0uz; line < full_lines; ++line)
            tier1[line].reg = Tr::set(~0ULL);

        constexpr size_t rem_slots = SLOT_COUNT % 512uz;
        if constexpr (rem_slots != 0uz)
            tier1[TIER1_LINES - 1uz].reg = std::apply([](auto... x) noexcept { return Tr::set(x...); }, make_prefix_words(rem_slots));
    }

    using header_type = HeaderT;
    using value_type  = T;

    static constexpr size_t capacity() noexcept { return SLOT_COUNT; }
    static constexpr size_t max_size() noexcept { return SLOT_COUNT; }

    size_t size() const noexcept
    {
        using Tr    = CacheLineMask::Tr;
        __m512i acc = Tr::zero();
        for (size_t line = 0uz; line < TIER1_LINES; ++line)
            acc = Tr::add(acc, tier1[line].free_counts());
        size_t free_total = static_cast<size_t>(Tr::reduce_add(acc));
        [[assume(free_total <= SLOT_COUNT)]];
        return SLOT_COUNT - free_total;
    }

    bool empty() const noexcept
    {
        constexpr size_t full_lines = SLOT_COUNT / 512uz;
        for (size_t line = 0uz; line < full_lines; ++line)
        {
            if (tier1[line].free_count() != 512uz)
                return false;
        }
        constexpr size_t rem_slots = SLOT_COUNT % 512uz;
        if constexpr (rem_slots != 0uz)
        {
            if (tier1[TIER1_LINES - 1uz].free_count() != rem_slots)
                return false;
        }
        return true;
    }


    bool full() const noexcept
    {
        return tier2.is_full();
    }

    auto &&operator[](this auto &&self, uint32_t idx) noexcept
    {
        [[assume(idx < SLOT_COUNT)]];
        auto *ptr = std::launder(reinterpret_cast<T *>(
            const_cast<std::byte *>(self.storage.data) + static_cast<size_t>(idx) * sizeof(T)));
        return std::forward_like<decltype(self)>(*ptr);
    }


    template <typename... Args>
        requires std::constructible_from<T, Args...>
    [[nodiscard]] uint32_t allocate(Args &&...args)
    {
        uint32_t line = [&]() noexcept -> uint32_t
        {
            if constexpr (TIER1_LINES <= 64uz)
                return std::countr_zero(CacheLineMask::Tr::lane0(tier2.reg));
            else
            {
                using Tr = CacheLineMask::Tr;
                uint8_t avail = tier2.avail_lanes();
                uint32_t lane = std::countr_zero(avail);
                uint64_t w    = Tr::get_lane(tier2.reg, lane % 8);
                return lane * 64u + std::countr_zero(w);
            }
        }();

        if (line < TIER1_LINES) [[likely]]
        {
            auto [sub, line_full] = tier1[line].allocate_bit();
            [[assume(sub < 512u)]];

            if (line_full) [[unlikely]]
                tier2.clear_bit(line);

            size_t idx = static_cast<size_t>(line) * 512uz + sub;
            [[assume(idx < SLOT_COUNT)]];

            std::construct_at(reinterpret_cast<T *>(storage.data + idx * sizeof(T)),
                          std::forward<Args>(args)...);

            return static_cast<uint32_t>(idx);
        }

        [] [[noreturn, gnu::cold, gnu::noinline]] ()
        {
            throw std::bad_alloc{};
        }();
    }

    bool deallocate(uint32_t idx) noexcept
    {
        [[assume(idx < SLOT_COUNT)]];
        std::destroy_at(std::launder(reinterpret_cast<T *>(
            storage.data + static_cast<size_t>(idx) * sizeof(T))));

        uint32_t line = idx / 512u;
        uint32_t sub  = idx % 512u;
        [[assume(line < TIER1_LINES)]];

        if (tier1[line].free_bit(sub)) [[unlikely]]
            return tier2.free_bit(line);
        return false;
    }

    template <typename Fn>
    void for_each_allocated(this auto &&self, Fn &&fn)
    {
        using Tr = CacheLineMask::Tr;
        const __m512i zero     = Tr::zero();
        const __m512i last_pad = std::apply([](auto... x) noexcept { return Tr::set(x...); }, LAST_LINE_PAD);
        const __m512i last_idx = Tr::set(TIER1_LINES - 1uz);

        for (size_t line = 0uz; line < TIER1_LINES; ++line)
        {
            auto is_last = Tr::cmpeq(Tr::set(line), last_idx);
            __m512i pad = Tr::blend(is_last, zero, last_pad);
            __m512i reg = _mm512_or_si512(self.tier1[line].reg, pad);

            if (Tr::cmpne(reg, Tr::all_ones()) == 0)
                continue;

            size_t line_base = line * 512uz;
            for (size_t w = 0uz; w < 8uz; ++w)
            {
                uint64_t taken_word = ~Tr::lane0(reg);
                size_t word_base    = line_base + w * 64uz;

                for (uint32_t bit : BitRange{taken_word})
                    std::forward<Fn>(fn)(std::forward<decltype(self)>(self)[static_cast<uint32_t>(word_base + bit)]);

                reg = Tr::alignr_left1(reg, zero);
            }
        }
    }
};

template <typename HeaderT, typename T, size_t SZ = std::max(4096uz, std::bit_ceil(alignof(T)))>
consteval size_t min_slab_size(size_t min_slots)
{
    if constexpr (SZ <= (1uz << 28))
    {
        if (Slab<HeaderT, T, SZ>::SLOT_COUNT >= min_slots)
            return SZ;
        return min_slab_size<HeaderT, T, (SZ << 1)>(min_slots);
    }
    throw "Requested min_slots exceeds maximum Slab size (256 MiB)";
}

template <typename T, size_t SLAB_SIZE = 256 * 1024, typename HeaderT = std::monostate>
    requires (std::has_single_bit(SLAB_SIZE) &&
              SLAB_SIZE >= 4096uz &&
              SLAB_SIZE <= (1uz << 28) &&
              SLAB_SIZE >= alignof(T))
struct alignas(SLAB_SIZE) SlabAllocator
{
    using value_type  = T;
    using header_type = HeaderT;
    using SlabT       = Slab<HeaderT, T, SLAB_SIZE>;

    static constexpr size_t SLAB_MASK = ~(SLAB_SIZE - 1uz);

    SlabT slabs[0];

    static auto *slab_from_element(auto *p) noexcept
    {
        auto base = std::bit_cast<uintptr_t>(p) & SLAB_MASK;
        auto *raw = std::start_lifetime_as<SlabT>(std::bit_cast<void *>(base));
        return &std::forward_like<decltype(*p)>(*raw);
    }

    auto &&slab(this auto &&self, size_t slab_idx = 0) noexcept
    {
        return std::forward_like<decltype(self)>(self.slabs[slab_idx]);
    }

    auto &&header(this auto &&self, size_t slab_idx = 0) noexcept
    {
        return std::forward_like<decltype(self)>(self.slabs[slab_idx].header);
    }

    static auto &&header_from(auto *p) noexcept
    {
        return std::forward_like<decltype(*p)>(slab_from_element(p)->header);
    }

    template <typename... Args>
        requires std::constructible_from<T, Args...>
    [[nodiscard]] T *allocate(size_t slab_idx, Args &&...args)
    {
        uint32_t idx = slabs[slab_idx].allocate(std::forward<Args>(args)...);
        return &slabs[slab_idx][idx];
    }

    static bool deallocate(T *p) noexcept
    {
        auto *s      = slab_from_element(p);
        auto offset  = static_cast<size_t>(std::bit_cast<const std::byte *>(p) - s->storage.data);
        uint32_t idx = static_cast<uint32_t>(offset / sizeof(T));
        [[assume(idx < SlabT::SLOT_COUNT)]];
        return s->deallocate(idx);
    }
};


