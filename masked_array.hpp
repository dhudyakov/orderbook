#pragma once

#include <bit>
#include <utility>
#include <memory>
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
        std::move_backward(&elems[pos], &elems[count], &elems[count + 1]);
        elems[pos] = std::forward<decltype(val)>(val);
    }

    void remove(uint32_t pos, uint32_t count)
    {
        remove(pos,1,count);
    }

    void remove(uint32_t pos, uint32_t len, uint32_t count)
    {
        [[assume(len >= 1u && pos + len <= count && count <= CAPACITY)]];
        std::move(&elems[pos + len], &elems[count], &elems[pos]);
    }

};

template <FastSimdElem ElemT, uint32_t CAPACITY, size_t ColIdx>
struct MaskedColumn<ElemT, CAPACITY, ColIdx>
{
    using Tr = RegTraits<ElemT>;
    using Raw = typename Tr::RawT;
    using MaskT = typename Tr::MaskT;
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

    void set(uint32_t idx, __m512i vbcast) noexcept
    {
        [[assume(idx < CAPACITY)]];
        regs[idx / LANES] = Tr::set_lane(regs[idx / LANES], idx % LANES, vbcast);
    }

    void insert(uint32_t pos, uint32_t count, ElemT val) noexcept
    {
        [[assume(pos <= count && count < CAPACITY)]];
        uint32_t target_reg = pos / LANES;
        uint32_t last_reg   = count / LANES;
        [[assume(target_reg <= last_reg && last_reg < NUM_REGS)]];

        auto cur = regs[last_reg];
        for (uint32_t r = last_reg; r > target_reg; --r)
        {
            auto prev = regs[r - 1u];
            regs[r] = Tr::alignr_right1(cur, prev);
            cur = prev;
        }

        uint32_t lane    = pos % LANES;
        regs[target_reg] = Tr::set_lane(
            Tr::alignr_right1(cur, (UINT64_MAX << 1) << lane, cur),
            lane,
            to_bits(val));
    }

    void remove(uint32_t pos, uint32_t count) noexcept
    {
        [[assume(pos < count && count <= CAPACITY)]];
        uint32_t target_reg = pos / LANES;
        uint32_t last_reg   = (count - 1u) / LANES;
        [[assume(target_reg <= last_reg && last_reg < NUM_REGS)]];

        uint32_t lane = pos % LANES;
        uint64_t mask = UINT64_MAX << lane;
        auto cur = regs[target_reg];
        for (uint32_t r = target_reg; r < last_reg; ++r)
        {
            auto next = regs[r + 1u];
            regs[r] = Tr::alignr_left1(cur, mask, next);
            cur          = next;
            mask         = UINT64_MAX;
        }
        regs[last_reg] = Tr::alignr_left1(cur, mask, Tr::zero());
    }

    void remove(uint32_t pos, uint32_t len, uint32_t count) noexcept
    {
        [[assume(len >= 1u && pos + len <= count && count <= CAPACITY)]];
        const uint32_t dst_reg  = pos / LANES;
        const uint32_t last_src = (count - 1u) / LANES;
        const uint32_t reg_off  = len / LANES;
        const uint32_t shift    = len % LANES;
        const uint32_t last_dst = last_src - reg_off;

        const __m512i vidx = Tr::add(Tr::iota(), Tr::set(shift));
        uint64_t mask      = UINT64_MAX << (pos % LANES);

        auto cur = regs[dst_reg + reg_off];
        for (uint32_t r = dst_reg; r < last_dst; ++r)
        {
            auto next = regs[r + reg_off + 1u];
            regs[r]   = Tr::blend(static_cast<typename Tr::MaskT>(mask), regs[r], Tr::permutex2var(cur, vidx, next));
            cur       = next;
            mask      = UINT64_MAX;
        }
        regs[last_dst] = Tr::blend(static_cast<typename Tr::MaskT>(mask), regs[last_dst], Tr::permutex2var(cur, vidx, Tr::zero()));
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

    static constexpr size_t capacity() { return CAPACITY; }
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
        constexpr uint32_t LANES       = 64 / sizeof(ElemT);
        constexpr uint32_t N_REGS      = (CAPACITY + LANES - 1) / LANES;
        constexpr uint32_t UNROLL_REGS = std::min(N_REGS, 4u);

        if constexpr (CAPACITY < 64)
            [[assume((active_mask >> CAPACITY) == 0)]];

        if (active_mask == 0)
            return {0u, false};

        __m512i vtarget = Tr::set(to_bits(key));
        const auto& col = column<Col>();
        std::pair<uint32_t, bool> res{};

        auto try_reg = [&] [[gnu::always_inline]] (uint32_t r) noexcept -> bool
        {
            auto reg_mask = static_cast<MaskT>(active_mask >> (r * LANES));
            auto reg = col.regs[r];
            auto m_bound = [=]() -> MaskT
            {
                if constexpr (comp(ElemT{0}, ElemT{1})) 
                    return Tr::cmple(reg_mask, vtarget, reg);
                if constexpr (comp(ElemT{1}, ElemT{0})) 
                    return Tr::cmpge(reg_mask, vtarget, reg);
            }();

            if (m_bound) [[likely]]
            {
                auto eq = Tr::cmpeq(reg_mask, vtarget, reg);        
                uint32_t pos = r * LANES + std::countr_zero(m_bound);
                [[assume(pos < CAPACITY && ((active_mask >> pos) & 1ULL) != 0)]];
                res = {pos, eq != 0};
                return true;
            }
            return false;
        };

        template for (constexpr uint32_t r : std::views::iota(0u, UNROLL_REGS))
        {
            if (try_reg(r))
                return res;
        }

        if constexpr (N_REGS > UNROLL_REGS)
        {
            for (uint32_t r = UNROLL_REGS; r < N_REGS; ++r)
            {
                if (try_reg(r))
                    return res;
            }
        }

        return {64u - std::countl_zero(active_mask), false}; 
    }

    template <typename... Args>
        requires(sizeof...(Args) == sizeof...(ElemTs))
    void insert(uint32_t pos, Args &&...vals)
    {
        [[assume(pos < CAPACITY)]];
        constexpr uint64_t FULL_MASK = (CAPACITY == 64) ? ~0ULL : ((1ULL << CAPACITY) - 1);
        uint64_t bit = 1ULL << pos;
        uint32_t end_idx = 63u - std::countl_zero(((active_mask << 1) | bit) & FULL_MASK);
        [[assume(end_idx < CAPACITY)]];

        template for (constexpr size_t I : std::views::iota(0uz, sizeof...(ElemTs)))
        {
            column<I>().insert(pos, end_idx, std::forward<Args...[I]>(vals...[I]));
        }
        active_mask = (_pdep_u64(active_mask, ~bit) | bit) & FULL_MASK;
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

    void remove(uint32_t pos) noexcept
    {
        [[assume(pos < CAPACITY)]];
        uint64_t bit  = 1ULL << pos;
        uint32_t span = 64u - std::countl_zero(active_mask | bit);
        [[assume(span <= CAPACITY)]];

        template for (constexpr size_t I : std::views::iota(0uz, sizeof...(ElemTs)))
        {
            column<I>().remove(pos, span);
        }
        active_mask = _pext_u64(active_mask, ~bit);
    }

    void remove(uint32_t pos, uint32_t len) noexcept
    {
        [[assume(pos + len <= CAPACITY)]];
        uint32_t span = 64u - std::countl_zero(active_mask | _bzhi_u64(UINT64_MAX, pos + len));
        [[assume(span <= CAPACITY)]];

        template for (constexpr size_t I : std::views::iota(0uz, sizeof...(ElemTs)))
        {
            column<I>().remove(pos, len, span);
        }

        uint64_t low  = _bzhi_u64(active_mask, pos);
        uint64_t high = _bextr_u64(active_mask, pos + len, 64u - (pos + len)) << pos;
        active_mask   = low | high;
    }

    template <typename... Args>
        requires(sizeof...(Args) == sizeof...(ElemTs))
    void append(Args &&...vals) 
    {
        uint32_t idx = 64u - std::countl_zero(active_mask);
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
                    uint64_t batch_mask = _bzhi_u64(self.active_mask >> base, MAX_BATCH_LANES);
                    if (batch_mask == 0)
                        continue;

                    auto compress_col = [=, &self]<size_t Col>() -> __m512i
                    {
                        using ElemT = ElemTs...[Col];
                        using Tr    = RegTraits<ElemT>;
                        constexpr uint32_t COL_LANES = 64 / sizeof(ElemT);
                        uint32_t reg_idx  = base / COL_LANES;
                        uint32_t lane_off = base % COL_LANES;
                        auto col_mask     = static_cast<typename Tr::MaskT>(batch_mask << lane_off);
                        return Tr::compress(col_mask, self.template column<Col>().regs[reg_idx]);
                    };

                    bool keep_going = [=, &fn](auto ...v_cols) -> bool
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
    
    template <typename Fn>
    void gather_lanes(uint32_t dst_offset, uint64_t take_mask, Fn &&fn)
    {
        uint32_t cnt = std::popcount(take_mask);
        [[assume(dst_offset + cnt <= CAPACITY)]];

        auto lane_mask = _bzhi_u64(UINT64_MAX, cnt);
        __m512i vslots_u8{};
        if constexpr ((FastSimdElem<ElemTs> || ...))
        {
            [[assume(cnt <= MAX_BATCH_LANES)]];
            vslots_u8 = Avx512Ops<1>::compress(take_mask, Avx512Ops<1>::iota());
        }

        template for (constexpr size_t Col : std::views::iota(0uz, sizeof...(ElemTs)))
        {
            using ElemT = ElemTs...[Col];
            if constexpr (FastSimdElem<ElemT>)
            {
                auto *dst_ptr = static_cast<std::byte *>(static_cast<void *>(column<Col>().regs)) + dst_offset * sizeof(ElemT);
                RegTraits<ElemT>::storeu(dst_ptr, lane_mask, fn.template operator()<Col>(vslots_u8, lane_mask));
            }
            else
            {
                uint32_t out_idx = dst_offset;
                for (uint32_t slot : BitRange{take_mask})
                    column<Col>().set(out_idx++, fn.template operator()<Col>(slot));
            }
        }

        active_mask |= (_bzhi_u64(UINT64_MAX, cnt) << dst_offset);
    }

    template <size_t... SrcCols, typename DstLoc, uint32_t DstCap, ColumnElem... DstTs, typename... Gens>
        requires ((sizeof...(SrcCols) == 0 && sizeof...(Gens) == 0 && (std::same_as<ElemTs, DstTs> && ...)) ||
                  (sizeof...(SrcCols) == sizeof...(DstTs) &&
                   sizeof...(Gens) == (0uz + ... + (SrcCols >= sizeof...(ElemTs) ? 1uz : 0uz)) &&
                   ((SrcCols >= sizeof...(ElemTs) || std::same_as<ElemTs...[std::min<size_t>(SrcCols, sizeof...(ElemTs) - 1)], DstTs>) && ...)))
    uint64_t gather_to(this auto &&self, BasicMaskedArray<DstLoc, DstCap, DstTs...> &dst, uint32_t dst_offset, uint64_t src_mask, Gens &&...gens)
    {
        if constexpr (sizeof...(SrcCols) == 0)
        {
            return [&]<size_t... Is>(std::index_sequence<Is...>) {
                return std::forward<decltype(self)>(self).template gather_to<Is...>(dst, dst_offset, src_mask);
            }(std::index_sequence_for<DstTs...>{});
        }
        else
        {
            constexpr size_t NUM_SRC = sizeof...(ElemTs);
            constexpr auto SRC_MAP = []() consteval {
                std::array<size_t, sizeof...(SrcCols)> m{SrcCols...};
                for (size_t i = 0, g = 0; i < m.size(); ++i)
                    if (m[i] >= NUM_SRC) m[i] = NUM_SRC + g++;
                return m;
            }();
            constexpr uint32_t BATCH = std::remove_cvref_t<decltype(dst)>::MAX_BATCH_LANES;

            uint64_t rem      = src_mask;
            uint32_t cur_off  = dst_offset;
            uint64_t all_bits = 0;

            while (rem != 0)
            {
                uint64_t chunk = (BATCH == 64) ? rem : _pdep_u64(_bzhi_u64(UINT64_MAX, BATCH), rem);
                uint32_t cnt   = std::popcount(chunk);
                [[assume(cnt > 0)]];

                uint64_t out_offset   = cur_off;
                uint64_t move_mask    = chunk;
                uint64_t unchanged    = 0;

                if constexpr (std::same_as<std::remove_cvref_t<decltype(self)>, BasicMaskedArray<DstLoc, DstCap, DstTs...>>)
                {
                    if (&self == &dst)
                    {
                        uint64_t shifted = chunk >> cur_off;
                        unchanged        = (shifted ^ (shifted & (shifted + 1))) << cur_off;
                        move_mask        = chunk ^ unchanged;
                        out_offset      += std::popcount(unchanged);
                        if (move_mask == 0)
                        {
                            cur_off += cnt;
                            rem     ^= chunk;
                            continue;
                        }
                        dst.active_mask &= ~move_mask;
                    }
                }

                dst.gather_lanes(out_offset, move_mask, Overloaded
                {
                    [&]<size_t DstCol>(__m512i vslots_u8, uint64_t lane_mask) -> __m512i
                    {
                        constexpr size_t S = SRC_MAP[DstCol];
                        if constexpr (S < NUM_SRC)
                        {
                            using SrcT          = ElemTs...[S];
                            using Tr            = RegTraits<SrcT>;
                            const auto &src_col = self.template column<S>();

                            if constexpr (src_col.NUM_REGS == 1)
                                return Tr::permutexvar(Tr::cvtepu8(vslots_u8), src_col.regs[0]);
                            else if constexpr (src_col.NUM_REGS == 2)
                                return Tr::permutex2var(src_col.regs[0], Tr::cvtepu8(vslots_u8), src_col.regs[1]);
                            else if constexpr (src_col.NUM_REGS == 3)
                            {
                                constexpr uint32_t LANES = src_col.LANES;
                                __m512i idx  = Tr::cvtepu8(vslots_u8);
                                __m512i lo01 = Tr::permutex2var(src_col.regs[0], idx, src_col.regs[1]);
                                auto hi_mask = Tr::cmpge(idx, Tr::set(2u * LANES));
                                return Tr::permutexvar(lo01, hi_mask, idx, src_col.regs[2]);
                            }
                            else if constexpr (src_col.NUM_REGS == 4)
                            {
                                constexpr uint32_t LANES = src_col.LANES;
                                __m512i idx  = Tr::cvtepu8(vslots_u8);
                                __m512i lo01 = Tr::permutex2var(src_col.regs[0], idx, src_col.regs[1]);
                                __m512i hi23 = Tr::permutex2var(src_col.regs[2], idx, src_col.regs[3]);
                                auto hi_mask = Tr::cmpge(idx, Tr::set(2u * LANES));
                                return Tr::blend(hi_mask, lo01, hi23);
                            }
                            else
                                return Tr::gather(lane_mask, Avx512Ops<4>::cvtepu8(vslots_u8), src_col.regs);
                        }
                        else
                        {
                            return gens...[S - NUM_SRC](vslots_u8, lane_mask);
                        }
                    },
                    [&]<size_t DstCol>(uint32_t slot)
                    {
                        constexpr size_t S = SRC_MAP[DstCol];
                        if constexpr (S < NUM_SRC)
                            return std::move(self.template column<S>().get(slot));
                        else
                            return gens...[S - NUM_SRC](slot);
                    }
                });

                all_bits |= (_bzhi_u64(UINT64_MAX, std::popcount(move_mask)) << out_offset);
                cur_off  += cnt;
                rem      ^= chunk;
            }
            return all_bits;
        }
    }
    
    template <bool Sorted = false, typename Fn>
    void scatter_lanes(uint32_t count, __m512i vidx, uint64_t slot_bits, Fn &&fn)
    {
        [[assume(count > 0)]];
        [[assume((uint32_t)std::popcount(slot_bits) == count)]];
        [[assume((active_mask & slot_bits) == 0)]];
        if constexpr (CAPACITY < 64)
            [[assume((slot_bits >> CAPACITY) == 0)]];

        auto lane_mask = _bzhi_u32(UINT32_MAX, count);
        if constexpr ((FastSimdElem<ElemTs> || ...))
            [[assume(count <= MAX_BATCH_LANES)]];

        alignas(64) uint32_t dst_slots[16];
        if constexpr (!(FastSimdElem<ElemTs> && ...))
            _mm512_store_si512(dst_slots, vidx);

        template for (constexpr size_t Col : std::views::iota(0uz, sizeof...(ElemTs)))
        {
            using ElemT = ElemTs...[Col];
            if constexpr (FastSimdElem<ElemT>)
            {
                auto vdata = fn.template operator()<Col>(std::true_type{}, lane_mask);
                if constexpr (Sorted)
                    RegTraits<ElemT>::expand(column<Col>().regs, lane_mask, vidx, vdata);
                else
                    RegTraits<ElemT>::scatter(column<Col>().regs, lane_mask, vidx, vdata);
            }
            else
            {
                for (uint32_t i = count; i-- > 0;)
                    column<Col>().set(dst_slots[i], fn.template operator()<Col>(i));
            }
        }

        active_mask |= slot_bits;
    }

    // `vidx` holds up to 16 uint32_t destination indices (0..63) in 1 ZMM register
    template <bool Sorted = false, size_t... SrcCols, typename DstLoc, uint32_t DstCap, ColumnElem... DstTs, typename... Gens>
        requires ((sizeof...(SrcCols) == 0 && sizeof...(Gens) == 0 && (std::same_as<ElemTs, DstTs> && ...)) ||
                  (sizeof...(SrcCols) == sizeof...(DstTs) &&
                   sizeof...(Gens) == (0uz + ... + (SrcCols >= sizeof...(ElemTs) ? 1uz : 0uz)) &&
                   ((SrcCols >= sizeof...(ElemTs) || std::same_as<ElemTs...[std::min<size_t>(SrcCols, sizeof...(ElemTs) - 1)], DstTs>) && ...)))
    void scatter_to_impl(this auto &&self, BasicMaskedArray<DstLoc, DstCap, DstTs...> &dst, uint32_t src_offset, uint32_t count, __m512i vidx, Gens &&...gens)
    {
        if constexpr (sizeof...(SrcCols) == 0)
        {
            [&]<size_t... Is>(std::index_sequence<Is...>) {
                std::forward<decltype(self)>(self).template scatter_to_impl<Sorted, Is...>(dst, src_offset, count, vidx);
            }(std::index_sequence_for<DstTs...>{});
        }
        else
        {
            if constexpr (std::same_as<std::remove_cvref_t<decltype(self)>, BasicMaskedArray<DstLoc, DstCap, DstTs...>>)
                [[assume(&self != &dst)]];
            [[assume(count > 0 && count <= 16u)]];
            [[assume(src_offset + count <= CAPACITY)]];

            constexpr size_t NUM_SRC = sizeof...(ElemTs);
            constexpr auto SRC_MAP = []() consteval 
            {
                std::array<size_t, sizeof...(SrcCols)> m{SrcCols...};
                for (size_t i = 0, g = 0; i < m.size(); ++i)
                    if (m[i] >= NUM_SRC) m[i] = NUM_SRC + g++;
                return m;
            }();
            
            constexpr uint32_t BATCH = std::min<uint32_t>(std::remove_cvref_t<decltype(dst)>::MAX_BATCH_LANES, 16u);

            uint32_t cur_off = src_offset;
            uint32_t rem_cnt = count;
            __m512i cur_idx  = vidx;

            do
            {
                uint32_t chunk_cnt = std::min<uint32_t>(rem_cnt, BATCH);

                uint64_t chunk_bits = [&]() noexcept -> uint64_t
                {
                    using Ops64   = Avx512Ops<8>;
                    __m512i ones  = Ops64::set(1);
                    __m512i idxlo = Ops64::cvtepu32(cur_idx);
                    __m512i bits  = Ops64::sllv(static_cast<uint8_t>(_bzhi_u32(0xFFu, chunk_cnt)), ones, idxlo);
                    if constexpr (BATCH > 8)
                    {
                        uint8_t hi_mask = static_cast<uint8_t>(_bzhi_u32(0xFFu, chunk_cnt > 8 ? chunk_cnt - 8 : 0u));
                        __m512i idxhi = Ops64::cvtepu32(Avx512Ops<4>::alignr_left(cur_idx, Ops64::zero(), std::cw<8>));
                        __m512i bhi     = Ops64::sllv(hi_mask, ones, idxhi);
                        bits            = Ops64::bit_or(bits, bhi);
                    }
                    return Ops64::reduce_or(bits);
                }();

                dst.template scatter_lanes<Sorted>(chunk_cnt, cur_idx, chunk_bits, Overloaded
                {
                    [&]<size_t DstCol>(std::true_type, uint32_t lane_mask) -> __m512i
                    {
                        constexpr size_t S = SRC_MAP[DstCol];
                        if constexpr (S < NUM_SRC)
                        {
                            using Tr      = RegTraits<ElemTs...[S]>;
                            const auto *p = reinterpret_cast<const std::byte *>(self.template column<S>().regs) + cur_off * sizeof(ElemTs...[S]);
                            return Tr::loadu(static_cast<typename Tr::MaskT>(lane_mask), p);
                        }
                        else
                        {
                            return gens...[S - NUM_SRC](cur_off, lane_mask);
                        }
                    },
                    [&]<size_t DstCol>(uint32_t i)
                    {
                        constexpr size_t S = SRC_MAP[DstCol];
                        if constexpr (S < NUM_SRC)
                            return std::move(self.template column<S>().get(cur_off + i));
                        else
                            return gens...[S - NUM_SRC](cur_off + i);
                    }
                });

                cur_off += chunk_cnt;
                rem_cnt -= chunk_cnt;
                if constexpr (BATCH < 16)
                    cur_idx = Avx512Ops<4>::alignr_left(cur_idx, Avx512Ops<4>::zero(), std::cw<BATCH>);
            } while (rem_cnt != 0);
        }
    }

    template <size_t... SrcCols, typename DstLoc, uint32_t DstCap, ColumnElem... DstTs, typename... Gens>
        requires ((sizeof...(SrcCols) == 0 && sizeof...(Gens) == 0 && (std::same_as<ElemTs, DstTs> && ...)) ||
                  (sizeof...(SrcCols) == sizeof...(DstTs) &&
                   sizeof...(Gens) == (0uz + ... + (SrcCols >= sizeof...(ElemTs) ? 1uz : 0uz)) &&
                   ((SrcCols >= sizeof...(ElemTs) || std::same_as<ElemTs...[std::min<size_t>(SrcCols, sizeof...(ElemTs) - 1)], DstTs>) && ...)))
    void scatter_to(this auto &&self, BasicMaskedArray<DstLoc, DstCap, DstTs...> &dst, uint32_t src_offset, uint32_t count, __m512i vidx, Gens &&...gens)
    {
        std::forward<decltype(self)>(self).template scatter_to_impl<false, SrcCols...>(
            dst, src_offset, count, vidx, std::forward<Gens>(gens)...);
    }

    template <size_t... SrcCols, typename DstLoc, uint32_t DstCap, ColumnElem... DstTs, typename... Gens>
        requires ((sizeof...(SrcCols) == 0 && sizeof...(Gens) == 0 && (std::same_as<ElemTs, DstTs> && ...)) ||
                  (sizeof...(SrcCols) == sizeof...(DstTs) &&
                   sizeof...(Gens) == (0uz + ... + (SrcCols >= sizeof...(ElemTs) ? 1uz : 0uz)) &&
                   ((SrcCols >= sizeof...(ElemTs) || std::same_as<ElemTs...[std::min<size_t>(SrcCols, sizeof...(ElemTs) - 1)], DstTs>) && ...)))
    void expand_to(this auto &&self, BasicMaskedArray<DstLoc, DstCap, DstTs...> &dst, uint32_t src_offset, uint32_t count, __m512i vidx, Gens &&...gens)
    {
        std::forward<decltype(self)>(self).template scatter_to_impl<true, SrcCols...>(
            dst, src_offset, count, vidx, std::forward<Gens>(gens)...);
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

