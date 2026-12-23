#pragma once

#include <bit>
#include <utility>
#include <ranges>
#include <iterator>
#include <algorithm>
#include <functional>
#include <type_traits>
#include <cstddef>
#include <ranges>
#include <charconv>
#include <meta>

#include "avx512_ops.hpp"
#include "meta_helpers.hpp"

struct BitRange
{
    uint64_t mask;

    struct Iterator
    {
        uint64_t m;
        constexpr uint32_t operator*() const noexcept { return std::countr_zero(m); }
        constexpr Iterator &operator++() noexcept
        {
            m &= m - 1;
            return *this;
        }
        constexpr bool operator!=(std::default_sentinel_t) const noexcept { return m != 0; }
    };

    constexpr Iterator begin() const noexcept { return {mask}; }
    static constexpr std::default_sentinel_t end() noexcept { return {}; }
};


template <typename T>
concept ColumnElem = std::movable<T>;

template <typename T>
concept FastSimdElem = ColumnElem<T> && IndexableKey<T>;

template <ColumnElem ElemT, uint32_t CAPACITY, size_t ColIdx>
struct MaskedColumn
{
    alignas(64) ElemT elems[CAPACITY];

    auto &&top(this auto &&self)
    {
        return std::forward_like<decltype(self)>(self.elems[0]);
    }

    auto &&get(this auto &&self, uint32_t idx)
    {
        [[assume(idx < CAPACITY)]];
        return std::forward_like<decltype(self)>(self.elems[idx]);
    }

    void set(uint32_t idx, auto &&val)
    {
        [[assume(idx < CAPACITY)]];
        elems[idx] = std::forward<decltype(val)>(val);
    }

    void insert(uint32_t pos, uint32_t count, auto &&val)
    {
        [[assume(pos <= count && count < CAPACITY)]];
        for (uint32_t i = count; i > pos; --i)
        {
            elems[i] = std::move(elems[i - 1]);
        }
        elems[pos] = std::forward<decltype(val)>(val);
    }

    void remove(uint32_t pos, uint32_t count)
    {
        [[assume(pos < count && count <= CAPACITY)]];
        for (uint32_t i = pos + 1; i < count; ++i)
        {
            elems[i - 1] = std::move(elems[i]);
        }
        elems[count - 1] = ElemT{};
    }
};

template <FastSimdElem ElemT, uint32_t CAPACITY, size_t ColIdx>
struct MaskedColumn<ElemT, CAPACITY, ColIdx>
{
    using Tr = RegTraits<ElemT>;
    using Raw = typename Tr::RawT;
    static constexpr uint32_t LANES = 64 / sizeof(ElemT);
    static constexpr uint32_t NUM_REGS = align_up(CAPACITY, LANES) / LANES;

    __m512i regs[NUM_REGS];

    ElemT top() const noexcept
    {
        return std::bit_cast<ElemT>(Tr::lane0(regs[0]));
    }

    ElemT get(uint32_t idx) const noexcept
    {
        [[assume(idx < CAPACITY)]];
        return std::bit_cast<ElemT>(Tr::get_lane(regs[idx / LANES], idx % LANES));
    }

    void set(uint32_t idx, ElemT val) noexcept
    {
        [[assume(idx < CAPACITY)]];
        regs[idx / LANES] = Tr::set_lane(regs[idx / LANES], idx % LANES, to_bits(val));
    }

    void insert(uint32_t pos, uint32_t count, ElemT val) noexcept
    {
        [[assume(pos <= count && count < CAPACITY)]];
        uint32_t target_reg = pos / LANES;
        uint32_t last_reg = count / LANES;
        [[assume(target_reg <= last_reg && last_reg < NUM_REGS)]];

        for (uint32_t r = last_reg; r > target_reg; --r)
        {
            regs[r] = Tr::alignr_right1(regs[r], regs[r - 1]);
        }

        uint32_t lane = pos % LANES;

        regs[target_reg] = Tr::set_lane(
            Tr::alignr_right1(regs[target_reg], UINT64_MAX << (lane + 1), regs[target_reg]),
            lane,
            to_bits(val));
    }

    void remove(uint32_t pos, uint32_t count) noexcept
    {
        [[assume(pos < count && count <= CAPACITY)]];
        uint32_t target_reg = pos / LANES;
        uint32_t last_reg = (count - 1) / LANES;
        [[assume(target_reg <= last_reg && last_reg < NUM_REGS)]];

        uint32_t lane = pos % LANES;
        uint64_t mask = UINT64_MAX << lane;
        for (uint32_t r = target_reg; r < last_reg; ++r)
        {
            regs[r] = Tr::alignr_left1(regs[r], mask, regs[r + 1]);
            mask = UINT64_MAX;
        }
        regs[last_reg] = Tr::alignr_left1(regs[last_reg], mask, _mm512_setzero_si512());
    }
};


template <typename Seq, uint32_t CAPACITY, ColumnElem... ElemTs>
struct MaskedStorage;

template <size_t... Is, uint32_t CAP, ColumnElem... ElemTs>
    requires (CAP > 0 && CAP <= 64 && sizeof...(ElemTs) >= 1)
struct MaskedStorage<std::index_sequence<Is...>, CAP, ElemTs...>
    : MaskedColumn<ElemTs, CAP, Is>...
{
    static constexpr uint32_t MAX_BATCH_LANES = std::min({(FastSimdElem<ElemTs> ? uint32_t{64 / sizeof(ElemTs)} : 64U)...});
};

template <uint32_t CAPACITY, ColumnElem... ElemTs>
using MaskedArrayStorage = MaskedStorage<std::make_index_sequence<sizeof...(ElemTs)>, CAPACITY, ElemTs...>;


template <typename Locator, uint32_t CAPACITY, ColumnElem... ElemTs>
    requires (CAPACITY > 0 && CAPACITY <= 64 && sizeof...(ElemTs) >= 1)
struct BasicMaskedArray : Locator::template Type<MaskedArrayStorage<CAPACITY, ElemTs...>>
{
    using Storage = MaskedArrayStorage<CAPACITY, ElemTs...>;
    using Base    = typename Locator::template Type<Storage>;

    uint64_t active_mask = 0;

    BasicMaskedArray() requires std::default_initializable<Base> = default;

    template <typename... Args>
        requires (sizeof...(Args) >= 1 && std::constructible_from<Base, Args...>)
    explicit BasicMaskedArray(Args &&...args) noexcept(std::is_nothrow_constructible_v<Base, Args...>)
        : Base(std::forward<Args>(args)...)
    {
    }

    static constexpr uint32_t MAX_BATCH_LANES = Storage::MAX_BATCH_LANES;


    template <size_t Col = 0>
    constexpr auto &&column(this auto &&self) noexcept
    {
        using ColBase = MaskedColumn<ElemTs...[Col], CAPACITY, Col>;
        auto &&s = self.resolve();
        return std::forward_like<decltype(self)>(const_cast<ColBase &>(static_cast<const ColBase &>(s)));
    }

    template <size_t Col = 0>
    decltype(auto) top(this auto &&self)
    {
        [[assume((self.active_mask & 1ULL) != 0)]];
        return self.template column<Col>().top();
    }

    template <size_t Col = 0>
    decltype(auto) get(this auto &&self, uint32_t idx)
    {
        [[assume(idx < CAPACITY && self.contains(idx))]];
        return self.template column<Col>().get(idx);
    }

    constexpr void clear() { active_mask = 0; }
    constexpr bool is_empty() const { return active_mask == 0; }
    constexpr uint32_t count() const { return std::popcount(active_mask); }
    constexpr bool contains(uint32_t slot) const { return ((active_mask >> slot) & 1ULL) != 0; }

    template <typename... Args>
        requires(sizeof...(Args) == sizeof...(ElemTs))
    void set(uint32_t idx, Args &&...vals)
    {
        [[assume(idx < CAPACITY)]];
        template for (constexpr size_t I : std::views::iota(0uz, sizeof...(ElemTs)))
        {
            column<I>().set(idx, std::forward<Args...[I]>(vals...[I]));
        }
        active_mask |= (1ULL << idx);
    }

    constexpr void erase(uint32_t idx)
    {
        [[assume(idx < CAPACITY)]];
        erase_mask(1ULL << idx);
    }

    constexpr void erase_mask(uint64_t mask)
    {
        if constexpr (CAPACITY < 64)
            [[assume((mask >> CAPACITY) == 0)]];
        active_mask &= ~mask;
    }


    uint64_t lowest_n_mask(uint32_t n) const
    {
        [[assume(n > 0 && n <= 64)]];
        return _pdep_u64(_bzhi_u64(UINT64_MAX, n), active_mask);
    }


    template <size_t Col = 0, typename KeyT = ElemTs...[Col], typename Compare>
        requires FastSimdElem<ElemTs... [Col]>
    std::pair<uint32_t, bool> find(KeyT key, Compare comp) const 
    {
        using ElemT = ElemTs...[Col];
        using Tr    = RegTraits<ElemT>;
        using MaskT = typename Tr::MaskT;
        constexpr uint32_t LANES = 64 / sizeof(ElemT);
        constexpr uint32_t N_REGS = (CAPACITY + LANES - 1) / LANES;

        uint64_t valid_all = active_mask;
        if (valid_all == 0)
            return {0u, false};

        __m512i  vtarget = Tr::set(to_bits(key));
        const auto& col = column<Col>();

        for (uint32_t r = 0; r < N_REGS; ++r, valid_all >>= LANES) 
        {
            auto reg = col.regs[r];
            auto m_bound = [&]() -> MaskT
            {
                if constexpr (comp(ElemT{0}, ElemT{1})) 
                {
                    return Tr::cmple(valid_all, vtarget, reg);
                } 
                if constexpr (comp(ElemT{1}, ElemT{0})) 
                {
                    return Tr::cmpge(valid_all, vtarget, reg);
                }
            }();

            if (m_bound) 
            {
                auto eq = Tr::cmpeq(valid_all, vtarget, reg);        
                uint32_t pos = r * LANES + std::countr_zero(m_bound);
                [[assume(pos < CAPACITY && ((active_mask >> pos) & 1ULL) != 0)]];
                return {pos, eq != 0};
            }
        }

        if constexpr (CAPACITY < 64)
            [[assume((active_mask >> CAPACITY) == 0)]];
        return {64u - std::countl_zero(active_mask), false}; 
    }

    template <typename... Args>
        requires(sizeof...(Args) == sizeof...(ElemTs))
    void insert(uint32_t pos, Args &&...vals)
    {
        [[assume(pos < CAPACITY)]];
        uint64_t bit = 1ULL << pos;
        uint32_t end_idx = 63u - std::countl_zero((active_mask << 1) | bit);
        [[assume(end_idx < CAPACITY)]];

        template for (constexpr size_t I : std::views::iota(0uz, sizeof...(ElemTs)))
        {
            column<I>().insert(pos, end_idx, std::forward<Args...[I]>(vals...[I]));
        }
        active_mask = _pdep_u64(active_mask, ~bit) | bit;
    }

    template <size_t Col = 0, std::invocable<ElemTs... [Col] &> Fn>
    void update(uint32_t slot, Fn &&fn)
    {
        [[assume(slot < CAPACITY && contains(slot))]];
        if constexpr (FastSimdElem<ElemTs...[Col]>)
        {
            auto cur = get<Col>(slot);
            std::forward<Fn>(fn)(cur);
            column<Col>().set(slot, cur);
        }
        else
        {
            std::forward<Fn>(fn)(get<Col>(slot));
        }
    }

    void remove(uint32_t pos)
    {
        [[assume(pos < CAPACITY)]];
        uint64_t bit = 1ULL << pos;
        uint32_t count = 64u - std::countl_zero(active_mask | bit);
        [[assume(count <= CAPACITY)]];

        template for (constexpr size_t I : std::views::iota(0uz, sizeof...(ElemTs)))
        {
            column<I>().remove(pos, count);
        }
        active_mask = _pext_u64(active_mask, ~bit);
    }

    template <typename... Args>
        requires(sizeof...(Args) == sizeof...(ElemTs))
    void append(Args &&...vals) 
    {
        uint32_t idx = count();
        [[assume(idx < CAPACITY)]];
        active_mask |= (1ULL << idx);
        template for (constexpr size_t I : std::views::iota(0uz, sizeof...(ElemTs)))
        {
            column<I>().set(idx, std::forward<Args...[I]>(vals...[I]));
        }
    }

    template <size_t Col>
    void for_each_elem(this auto &&self, auto &&fn)
    {
        using ElemT = ElemTs...[Col];
        if constexpr (FastSimdElem<ElemT>)
        {
            using Tr = RegTraits<ElemT>;
            constexpr uint32_t LANES  = 64 / sizeof(ElemT);
            constexpr uint32_t N_REGS = (CAPACITY + LANES - 1) / LANES;
            auto &col = self.template column<Col>();

            template for (constexpr uint32_t r : std::views::iota(0u, N_REGS))
            {
                auto reg_mask = static_cast<typename Tr::MaskT>(self.active_mask >> (r * LANES));
                std::forward<decltype(fn)>(fn)(reg_mask, col.regs[r]);
            }
        }
        else
        {
            for (uint32_t slot : BitRange{self.active_mask})
            {
                std::forward<decltype(fn)>(fn)(self.template get<Col>(slot));
            }
        }
    }

    void for_each(this auto &&self, auto &&fn)
    {
        [&]<size_t... Is>(std::index_sequence<Is...>)
        {
            if constexpr ((RegElem<ElemTs> && ...))
            {
                constexpr uint32_t NUM_BATCHES = align_up(CAPACITY, MAX_BATCH_LANES) / MAX_BATCH_LANES;

                for (uint32_t b = 0; b < NUM_BATCHES; ++b)
                {
                    uint32_t base = b * MAX_BATCH_LANES;
                    uint64_t batch_mask = (self.active_mask >> base) & ((1ULL << MAX_BATCH_LANES) - 1);
                    if (batch_mask == 0)
                        continue;

                    auto compress_col = [&]<size_t Col>() -> __m512i
                    {
                        using ElemT = ElemTs...[Col];
                        using Tr    = RegTraits<ElemT>;
                        constexpr uint32_t COL_LANES = 64 / sizeof(ElemT);
                        uint32_t reg_idx  = base / COL_LANES;
                        uint32_t lane_off = base % COL_LANES;
                        auto col_mask     = static_cast<typename Tr::MaskT>(batch_mask << lane_off);
                        return Tr::compress(col_mask, self.template column<Col>().regs[reg_idx]);
                    };

                    bool keep_going = [&](auto ...v_cols) -> bool
                    {
                        for (uint32_t bit : BitRange{batch_mask})
                        {
                            uint32_t idx = base + bit;

                            using RetT = decltype(std::forward<decltype(fn)>(fn)(idx,
                                std::bit_cast<ElemTs...[Is]>(RegTraits<ElemTs...[Is]>::lane0(v_cols))...));

                            if constexpr (std::is_same_v<RetT, bool>)
                            {
                                if (!std::forward<decltype(fn)>(fn)(idx,
                                        std::bit_cast<ElemTs...[Is]>(RegTraits<ElemTs...[Is]>::lane0(v_cols))...))
                                    return false;
                            }
                            else
                            {
                                std::forward<decltype(fn)>(fn)(idx,
                                    std::bit_cast<ElemTs...[Is]>(RegTraits<ElemTs...[Is]>::lane0(v_cols))...);
                            }

                            ((v_cols = RegTraits<ElemTs...[Is]>::alignr_left1(v_cols, v_cols)), ...);
                        }
                        return true;
                    }(compress_col.template operator()<Is>()...);

                    if (!keep_going)
                        return;
                }
            }
            else
            {
                for (uint32_t idx : BitRange{self.active_mask})
                {
                    using RetT = decltype(std::forward<decltype(fn)>(fn)(idx,
                        std::forward_like<decltype(self)>(self.template get<Is>(idx))...));

                    if constexpr (std::is_same_v<RetT, bool>)
                    {
                        if (!std::forward<decltype(fn)>(fn)(idx,
                                std::forward_like<decltype(self)>(self.template get<Is>(idx))...))
                            return;
                    }
                    else
                    {
                        std::forward<decltype(fn)>(fn)(idx,
                            std::forward_like<decltype(self)>(self.template get<Is>(idx))...);
                    }
                }
            }
        }(std::index_sequence_for<ElemTs...>{});
    }

    // Sparse this.column<SrcCol>[take_mask] -> contiguous dst.column<DstCol>[dst_offset ...]
    template <size_t SrcCol = 0, size_t DstCol = 0, typename DstLoc, uint32_t DstCap, ColumnElem... DstTs>
    void gather_to(this auto &&self, BasicMaskedArray<DstLoc, DstCap, DstTs...> &dst, uint32_t dst_offset, uint64_t take_mask)
    {
        [[assume(take_mask != 0)]];
        [[assume((take_mask & ~self.active_mask) == 0)]];
        uint32_t cnt = std::popcount(take_mask);
        [[assume(dst_offset + cnt <= DstCap)]];


        if constexpr (FastSimdElem<ElemTs...[SrcCol]> && FastSimdElem<DstTs...[DstCol]>)
        {
            [[assume(cnt <= MAX_BATCH_LANES)]];
            using ElemT = ElemTs...[SrcCol];
            using Tr = RegTraits<ElemT>;
            auto lane_mask = _bzhi_u32(UINT32_MAX, cnt);
            using ByteOps = Avx512Ops<1>;
            __m512i compressed = ByteOps::compress(take_mask, ByteOps::iota());
            __m512i gathered = Tr::gather_u32_idx(lane_mask, _mm512_cvtepu8_epi32(_mm512_castsi512_si128(compressed)), self.template column<SrcCol>().regs);

            auto *dst_bytes = reinterpret_cast<std::byte *>(dst.template column<DstCol>().regs) + dst_offset * sizeof(ElemT);
            Tr::storeu(dst_bytes, lane_mask, gathered);
        }
        else
        {
            auto &src_col = self.template column<SrcCol>();
            auto &dst_col = dst.template column<DstCol>();
            uint32_t out_idx = dst_offset;

            if constexpr (std::same_as<std::remove_cvref_t<decltype(self)>, BasicMaskedArray<DstLoc, DstCap, DstTs...>>)
            {
                if (&self == &dst)
                {
                    for (uint32_t slot : BitRange{take_mask})
                    {
                        if (slot != out_idx)
                            dst_col.set(out_idx, std::move(src_col.get(slot)));
                        ++out_idx;
                    }
                    dst.active_mask |= (_bzhi_u64(UINT64_MAX, cnt) << dst_offset);
                    return;
                }
            }

            for (uint32_t slot : BitRange{take_mask})
            {
                dst_col.set(out_idx++, std::move(src_col.get(slot)));
            }
        }

        dst.active_mask |= (_bzhi_u64(UINT64_MAX, cnt) << dst_offset);
    }

    
    // Contiguous src.column<SrcCol>[src_offset .. src_offset + count - 1] -> sparse this.column<DstCol>[vidx32[i]]
    template <size_t SrcCol = 0, size_t DstCol = 0, typename SrcLoc, uint32_t SrcCap, ColumnElem... SrcTs>
    void scatter_from(BasicMaskedArray<SrcLoc, SrcCap, SrcTs...> &src, uint32_t src_offset, uint32_t count, __m512i vidx32, uint64_t slot_bits)
    {
        [[assume(count > 0 && src_offset + count <= SrcCap)]];
        [[assume((uint32_t)std::popcount(slot_bits) == count)]];
        if constexpr (CAPACITY < 64)
            [[assume((slot_bits >> CAPACITY) == 0)]];

        if constexpr (FastSimdElem<SrcTs...[SrcCol]> && FastSimdElem<ElemTs...[DstCol]>)
        {
            [[assume(count <= MAX_BATCH_LANES)]];
            using ElemT = ElemTs...[DstCol];
            using Ops = RegTraits<ElemT>;
            auto lane_mask = _bzhi_u32(UINT32_MAX, count);
            const auto *src_bytes = reinterpret_cast<const std::byte *>(src.template column<SrcCol>().regs) + src_offset * sizeof(ElemT);
            Ops::scatter_u32_idx(column<DstCol>().regs, lane_mask, vidx32, Ops::loadu(lane_mask, src_bytes));
        }
        else
        {
            auto &src_col = src.template column<SrcCol>();
            auto &dst_col = column<DstCol>();
            uint32_t in_idx = src_offset;

            for (uint32_t slot : BitRange{slot_bits})
            {
                dst_col.set(slot, std::move(src_col.get(in_idx++)));
            }
        }

        active_mask |= slot_bits;
    }
};


struct EmbeddedStorage
{
    template <typename S>
    struct Type
    {
        using Storage = S;
        Storage storage;
        auto &&resolve(this auto &&self) noexcept { return std::forward_like<decltype(self)>(self.storage); }
    };
};

struct StoragePtr
{
    template <typename S>
    struct Type
    {
        using Storage = S;
        Storage *ptr = nullptr;

        Type() = default;
        constexpr explicit Type(Storage &s) noexcept : ptr(&s) {}
        constexpr explicit Type(Storage *p) noexcept : ptr(p) {}

        auto &&resolve(this auto &&self) noexcept { return std::forward_like<decltype(self)>(*self.ptr); }
    };
};


template <ptrdiff_t OFFSET_VAL>
struct StorageOffset
{
    static constexpr ptrdiff_t OFFSET = OFFSET_VAL;

    template <typename S>
    struct Type
    {
        using Storage = S;
        static constexpr ptrdiff_t OFFSET = OFFSET_VAL;

        auto &&resolve(this auto &&self) noexcept
        {
            auto *raw = std::assume_aligned<64>(
                const_cast<std::byte *>(static_cast<const std::byte *>(static_cast<const void *>(&self))) + OFFSET);
            return std::forward_like<decltype(self)>(*std::start_lifetime_as<Storage>(raw));
        }
    };
};


template <typename Spec, typename... TailMembers>
    requires (sizeof...(TailMembers) >= 1)
struct rebind_offset
{
    static consteval std::meta::info rebind(std::meta::info info, ptrdiff_t val)
    {
        return map_template_args(info, [val](std::meta::info tmpl, auto args) -> std::optional<std::meta::info>
        {
            if (tmpl != ^^StorageOffset)
                return std::nullopt;
            args[0] = std::meta::reflect_constant(val);
            return std::meta::substitute(tmpl, args);
        });
    }

    using DummyOffset = typename [: rebind(^^Spec, std::numeric_limits<ptrdiff_t>::min()) :];
    using type = typename [: rebind(^^Spec, StructTuple<DummyOffset, TailMembers...>::OFFSETS.back()) :];
};

template <typename Spec, typename... TailMembers>
using rebind_offset_t = typename rebind_offset<Spec, TailMembers...>::type;


consteval bool has_valid_storage_offset(std::meta::info array_member, std::meta::info storage_member)
{
    auto top_class = std::meta::parent_of(storage_member);
    auto arr_off   = field_offset(top_class, array_member);
    auto stg_off   = field_offset(top_class, storage_member);
    if (!arr_off || !stg_off)
        return false;

    bool valid = false;
    map_template_args(std::meta::type_of(array_member), [&](std::meta::info tmpl, auto args) -> std::optional<std::meta::info>
    {
        if (tmpl != ^^StorageOffset)
            return std::nullopt;
        valid = (*arr_off + std::meta::extract<ptrdiff_t>(args[0]) == *stg_off);
        return std::meta::substitute(tmpl, args);
    });
    return valid;
}



template <uint32_t CAPACITY, ColumnElem... ElemTs>
using MaskedArray = BasicMaskedArray<EmbeddedStorage, CAPACITY, ElemTs...>;

template <uint32_t CAPACITY, ColumnElem... ElemTs>
using PtrMaskedArray = BasicMaskedArray<StoragePtr, CAPACITY, ElemTs...>;

template <uint32_t CAPACITY, ptrdiff_t OFFSET, ColumnElem... ElemTs>
using OffsetMaskedArray = BasicMaskedArray<StorageOffset<OFFSET>, CAPACITY, ElemTs...>;

template <uint32_t CAPACITY, ptrdiff_t OFFSET, ColumnElem... ElemTs>
using ExternalMaskedArray = std::conditional_t<
    OFFSET == 0,
    PtrMaskedArray<CAPACITY, ElemTs...>,
    OffsetMaskedArray<CAPACITY, OFFSET, ElemTs...>>;

