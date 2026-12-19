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
        return std::forward_like<decltype(self)>(self.elems[idx]);
    }

    void set(uint32_t idx, auto &&val)
    {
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
    static constexpr uint32_t NUM_REGS = (CAPACITY + LANES - 1) / LANES;

    __m512i regs[NUM_REGS];

    ElemT top() const noexcept
    {
        return std::bit_cast<ElemT>(Tr::lane0(regs[0]));
    }

    ElemT get(uint32_t idx) const noexcept
    {
        return std::bit_cast<ElemT>(Tr::get_lane(regs[idx / LANES], idx % LANES));
    }

    void set(uint32_t idx, ElemT val) noexcept
    {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
        regs[idx / LANES] = Tr::set_lane(regs[idx / LANES], idx % LANES, to_bits(val));
#pragma GCC diagnostic pop
    }

    void insert(uint32_t pos, uint32_t count, ElemT val) noexcept
    {
        uint32_t target_reg = pos / LANES;
        uint32_t last_reg = count / LANES;
        [[assume(target_reg <= last_reg && last_reg < NUM_REGS)]];

        for (uint32_t r = last_reg; r > target_reg; --r)
        {
            regs[r] = Tr::alignr_right1(regs[r], regs[r - 1]);
        }

        uint32_t lane = pos % LANES;

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
        regs[target_reg] = Tr::set_lane(
            Tr::alignr_right1(regs[target_reg], UINT64_MAX << (lane + 1), regs[target_reg]),
            lane,
            to_bits(val));
#pragma GCC diagnostic pop
    }

    void remove(uint32_t pos, uint32_t count) noexcept
    {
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

template <size_t... Is, uint32_t CAPACITY, ColumnElem... ElemTs>
struct MaskedStorage<std::index_sequence<Is...>, CAPACITY, ElemTs...>
    : MaskedColumn<ElemTs, CAPACITY, Is>...
{
};

template <uint32_t CAPACITY, ColumnElem... ElemTs>
using MaskedArrayStorage = MaskedStorage<std::make_index_sequence<sizeof...(ElemTs)>, CAPACITY, ElemTs...>;

template <ColumnElem T>
consteval uint32_t column_batch_lanes()
{
    if constexpr (FastSimdElem<T>)
    {
        return 64 / sizeof(T);
    }
    else
    {
        return 64;
    }
}

template <uint32_t CAPACITY, ptrdiff_t STORAGE_OFFSET, ColumnElem... ElemTs>
    requires(CAPACITY > 0 && CAPACITY <= 64 && sizeof...(ElemTs) >= 1)
struct OffsetMaskedArray
{
    using Storage = MaskedArrayStorage<CAPACITY, ElemTs...>;
    using Self = OffsetMaskedArray;

    uint64_t active_mask = 0;

    static constexpr ptrdiff_t OFFSET = STORAGE_OFFSET;
    static constexpr uint32_t MAX_BATCH_LANES = std::min({column_batch_lanes<ElemTs>()...});

    template <size_t Col = 0>
    constexpr auto &&column(this auto &&self) noexcept
    {
        using Base = MaskedColumn<ElemTs...[Col], CAPACITY, Col>;
        const OffsetMaskedArray &base = self;
        auto *raw = std::assume_aligned<64>(
            const_cast<std::byte *>(static_cast<const std::byte *>(static_cast<const void*>(&base))) + STORAGE_OFFSET);
        return std::forward_like<decltype(self)>(
            static_cast<Base &>(*std::start_lifetime_as<Storage>(raw)));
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
        template for (constexpr size_t I : std::views::iota(0uz, sizeof...(ElemTs)))
        {
            column<I>().set(idx, std::forward<Args...[I]>(vals...[I]));
        }
        active_mask |= (1ULL << idx);
    }

    constexpr void erase(uint32_t idx)
    {
        erase_mask(1ULL << idx);
    }

    uint64_t lowest_n_mask(uint32_t n) const
    {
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
        __m512i  vtarget = Tr::set(to_bits(key));
        const auto& col = column<Col>();

        for (uint32_t r = 0; r < N_REGS && valid_all; ++r, valid_all >>= LANES) 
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
        return {64u - std::countl_zero(active_mask), false}; 
    }

    constexpr void erase_mask(uint64_t mask)
    {
        active_mask &= ~mask;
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
        [[assume(count < CAPACITY)]];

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
                constexpr uint32_t NUM_BATCHES = (CAPACITY + MAX_BATCH_LANES - 1) / MAX_BATCH_LANES;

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
    template <size_t SrcCol = 0, size_t DstCol = 0, uint32_t DstCap, ptrdiff_t DstOff, ColumnElem... DstTs>
    void gather_to(this auto &&self, OffsetMaskedArray<DstCap, DstOff, DstTs...> &dst, uint32_t dst_offset, uint64_t take_mask)
    {
        if (!take_mask)
            return;

        uint32_t cnt = std::popcount(take_mask);

        if constexpr (FastSimdElem<ElemTs...[SrcCol]> && FastSimdElem<DstTs...[DstCol]>)
        {
            alignas(64) static constexpr uint8_t OFFSETS[64] = 
            {
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
            };

            using ElemT = ElemTs...[SrcCol];
            using Tr = RegTraits<ElemT>;
            auto lane_mask = _bzhi_u32(UINT32_MAX, cnt);
            using ByteOps = Avx512Ops<1>;
            __m512i compressed = ByteOps::compress(take_mask, ByteOps::load(OFFSETS));
            __m512i gathered = Tr::gather_u32_idx(lane_mask, _mm512_cvtepu8_epi32(_mm512_castsi512_si128(compressed)), self.template column<SrcCol>().regs);

            auto *dst_bytes = reinterpret_cast<std::byte *>(dst.template column<DstCol>().regs) + dst_offset * sizeof(ElemT);
            Tr::storeu(dst_bytes, lane_mask, gathered);
        }
        else
        {
            auto &src_col = self.template column<SrcCol>();
            auto &dst_col = dst.template column<DstCol>();
            uint32_t out_idx = dst_offset;

            for (uint32_t slot : BitRange{take_mask})
            {
                dst_col.set(out_idx++, std::move(src_col.get(slot)));
            }
        }

        dst.active_mask |= (_bzhi_u64(UINT64_MAX, cnt) << dst_offset);
    }

    
    // Contiguous src.column<SrcCol>[src_offset .. src_offset + count - 1] -> sparse this.column<DstCol>[vidx32[i]]
    template <size_t SrcCol = 0, size_t DstCol = 0, uint32_t SrcCap, ptrdiff_t SrcOff, ColumnElem... SrcTs>
    void scatter_from(OffsetMaskedArray<SrcCap, SrcOff, SrcTs...> &src, uint32_t src_offset, uint32_t count, __m512i vidx32, uint64_t slot_bits)
    {
        if (!count)
            return;

        if constexpr (FastSimdElem<SrcTs...[SrcCol]> && FastSimdElem<ElemTs...[DstCol]>)
        {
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

consteval std::string member_name(unsigned idx)
{
    char buf[16] = {'m'};
    auto [ptr, _] = std::to_chars(buf + 1, buf + sizeof(buf), idx);
    return std::string(buf, ptr);
}

template <typename... Ts>
struct StructTuple
{
    struct Type;
    consteval
    {
        unsigned i = 0;
        std::meta::define_aggregate(^^Type, {
            std::meta::data_member_spec(^^Ts, {.name = member_name(i++), .alignment = {}, .bit_width = {}, .no_unique_address = false})...
        });
    }

    static constexpr auto OFFSETS = []() consteval
    {
        auto members = std::meta::nonstatic_data_members_of(^^Type, std::meta::access_context::unchecked());
        std::array<size_t, sizeof...(Ts)> offsets{};
        for (size_t i = 0; i < sizeof...(Ts); ++i)
            offsets[i] = std::meta::offset_of(members[i]).bytes;
        return offsets;
    }();
};

template <typename... Ts>
struct PackedStruct : StructTuple<Ts...>::Type {};

template <size_t I, typename... Ts>
constexpr auto &&get(PackedStruct<Ts...> &s) noexcept
{
    constexpr auto mem = std::meta::nonstatic_data_members_of(
        ^^typename StructTuple<Ts...>::Type, std::meta::access_context::unchecked())[I];
    return s.[:mem:];
}

template <size_t I, typename... Ts>
constexpr auto &&get(const PackedStruct<Ts...> &s) noexcept
{
    constexpr auto mem = std::meta::nonstatic_data_members_of(
        ^^typename StructTuple<Ts...>::Type, std::meta::access_context::unchecked())[I];
    return s.[:mem:];
}

template <typename T, typename... Ts>
constexpr auto &&get(PackedStruct<Ts...> &s) noexcept
{
    constexpr size_t IDX = []() consteval
    {
        std::array matches{std::same_as<T, Ts>...};
        return std::distance(matches.begin(), std::ranges::find(matches, true));
    }();
    return get<IDX>(s);
}

template <size_t OFFSET_IDX, typename Spec, typename... TailMembers>
    requires (sizeof...(TailMembers) >= 1)
struct RebindOffset
{
    static consteval std::meta::info rebind(ptrdiff_t val)
    {
        auto args = std::meta::template_arguments_of(^^Spec);
        args[OFFSET_IDX] = std::meta::reflect_constant(val);
        return std::meta::substitute(std::meta::template_of(^^Spec), args);
    }

    using ZeroOffset = typename [: rebind(0) :];
    using type = typename [: rebind(StructTuple<ZeroOffset, TailMembers...>::OFFSETS.back()) :];
};

template <size_t OFFSET_IDX, typename Spec, typename... TailMembers>
using BoundStorageType = typename RebindOffset<OFFSET_IDX, Spec, TailMembers...>::type;

consteval bool has_valid_storage_offset(std::meta::info array_member, std::meta::info storage_member)
{
    auto expected = std::meta::extract<ptrdiff_t>(std::meta::template_arguments_of(std::meta::type_of(array_member))[1]);
    return std::meta::offset_of(array_member).bytes + expected == std::meta::offset_of(storage_member).bytes;
}

template <uint32_t CAPACITY, ColumnElem... ElemTs>
    requires(CAPACITY > 0 && CAPACITY <= 64 && sizeof...(ElemTs) >= 1)
struct MaskedArray : BoundStorageType<
    1,
    OffsetMaskedArray<CAPACITY, 0, ElemTs...>,
    MaskedArrayStorage<CAPACITY, ElemTs...>>
{
    MaskedArrayStorage<CAPACITY, ElemTs...> storage;
};
