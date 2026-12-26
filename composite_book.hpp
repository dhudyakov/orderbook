#pragma once

#include <array>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <numeric>
#include <ranges>
#include <utility>
#include "book.hpp"


template <std::unsigned_integral PriceT, PriceT TICK_SIZE, uint32_t MAX_BUCKETS = 256>
    requires(FastSimdElem<PriceT> && TICK_SIZE >= 1)
struct VenueSpec
{
    using Price = PriceT;
    static constexpr PriceT tick_size = TICK_SIZE;
};

template <size_t N, uint32_t CHUNKS, typename ElemT, typename Fn>
inline constexpr auto make_array(Fn &&fn) noexcept
{
    constexpr size_t VEC_LANES = sizeof(__m512i) / sizeof(ElemT);
    std::array<ElemT, CHUNKS * VEC_LANES> res{};
    template for (constexpr size_t I : std::views::iota(0uz, N))
        res[I] = fn.template operator()<I>();
    return res;
}

template <uint32_t MIN_LEVELS, size_t MAX_LEVELS, typename Compare, typename... Specs>
    requires(MIN_LEVELS >= 1 && sizeof...(Specs) >= 1 && sizeof...(Specs) <= 64)
class CompositeBook
{

public:
    static constexpr uint32_t NUM_VENUES = sizeof...(Specs);

    static constexpr uint64_t COMPOSITE_TICK = []() consteval
    {
        uint64_t l = 1;
        ((l = std::lcm(l, uint64_t{Specs::tick_size})), ...);
        return l;
    }();

    using PriceT = decltype([]() consteval
    {
        constexpr __uint128_t max_scaled = std::max({
            (__uint128_t{std::numeric_limits<typename Specs::Price>::max()} *
             (COMPOSITE_TICK / Specs::tick_size))...
        });
        static_assert(max_scaled <= UINT64_MAX);
        if constexpr (max_scaled <= UINT32_MAX && (COMPOSITE_TICK << 6) <= UINT32_MAX)
            return uint32_t{};
        else
            return uint64_t{};
    }());
    
    using QtyT = uint32_t;

    static constexpr uint32_t P_LANES  = RegTraits<PriceT>::LANES;
    static constexpr uint32_t Q_LANES  = RegTraits<QtyT>::LANES;
    static constexpr uint32_t P_CHUNKS = align_up(NUM_VENUES, P_LANES) / P_LANES;
    static constexpr uint32_t Q_CHUNKS = align_up(NUM_VENUES, Q_LANES) / Q_LANES;


    static constexpr PriceT TICK_SIZE = static_cast<PriceT>(COMPOSITE_TICK);
    static_assert((uint64_t{TICK_SIZE} << 6) < (1ULL << 52));

    alignas(64) static constexpr auto MULTIPLIERS = make_array<NUM_VENUES, P_CHUNKS, PriceT>([]<size_t I>() 
    { 
        return static_cast<PriceT>(COMPOSITE_TICK / Specs...[I]::tick_size); 
    });

    using MergedTop = MaskedArray<MIN_LEVELS, PriceT, QtyT, uint64_t>;



private:
    using PTr = RegTraits<PriceT>;
    using QTr = RegTraits<QtyT>;
    using IdxTr = RegTraits<uint32_t>;
    using PMaskT = typename PTr::MaskT;
    using QMaskT = typename QTr::MaskT;

    static constexpr Compare comp{};

    template <typename VenuePriceT>
    using SharedPool = BucketPool<(0 + ... + (std::same_as<typename Specs::Price, VenuePriceT> ? MAX_LEVELS : 0uz)), VenuePriceT, QtyT>;

    static consteval std::meta::info make_pools_tuple()
    {
        std::vector<std::meta::info> pools;
        for (auto p : std::array{^^typename Specs::Price...})
        {
            auto pool = std::meta::dealias(std::meta::substitute(^^SharedPool, {p}));
            if (!std::ranges::contains(pools, pool))
                pools.push_back(pool);
        }
        return std::meta::substitute(^^PackedStruct, pools);
    }

    using VenuePoolsTuple = typename [: make_pools_tuple() :];


    template <typename Spec>
    using VenueBook = BasicBook<
        SharedPool<typename Spec::Price>,
        Spec::tick_size,
        StoragePtr,
        MIN_LEVELS,
        Compare>;

    template <typename Spec>
    using VenueTopStorage = typename VenueBook<Spec>::Top::Storage;

    using TopStoragesLayout = StructTuple<VenueTopStorage<Specs>...>;
    using TopStoragesStruct = typename TopStoragesLayout::Type;
    using VenueBooksTuple   = PackedStruct<VenueBook<Specs>...>;


    template <typename ElemT>
    struct ChunkVecs
    {
        static constexpr uint32_t W = sizeof(__m512i) / sizeof(ElemT);
        static constexpr uint32_t CHUNKS = align_up(NUM_VENUES, W) / W;
        using MaskT = typename RegTraits<ElemT>::MaskT;

        __m512i v[CHUNKS];

        constexpr auto &&operator[](this auto &&self, size_t i) noexcept
        {
            return std::forward_like<decltype(self)>(self.v[i]);
        }

        template <typename Out = ChunkVecs, typename Fn>
        static constexpr Out build(Fn &&fn) noexcept
        {
            Out res{};
            template for (constexpr uint32_t c : std::views::iota(0U, CHUNKS))
                res[c] = fn.template operator()<c>();
            return res;
        }

        static auto load(const auto &arr) noexcept
        {
            return build<ChunkVecs>([&]<uint32_t c>() noexcept
            {
                return IdxTr::loadu(arr.data() + c * W);
            });
        }

        auto add_shifted(const ChunkVecs &counts, const ChunkVecs &shifts) const noexcept
        {
            return build<ChunkVecs>([&]<uint32_t c>() noexcept
            {
                return IdxTr::add(v[c], IdxTr::sllv(counts[c], shifts[c]));
            });
        }

        auto cmplt(uint64_t valid, const ChunkVecs &end) const noexcept
        {
            return build<std::array<MaskT, CHUNKS>>([=, this, &end]<uint32_t c>() noexcept
            {
                auto mask = static_cast<MaskT>(valid >> (c * W));
                return static_cast<MaskT>(IdxTr::cmplt(mask, v[c], end[c]));
            });
        }
    };

    VenuePoolsTuple   venue_pools;
    VenueBooksTuple   venue_books;
    MergedTop top{};
    TopStoragesStruct top_storages;
    
    static constexpr auto STORAGE_START   = StructTuple<VenuePoolsTuple, VenueBooksTuple, MergedTop,TopStoragesStruct>::OFFSETS[3];
    static constexpr auto STORAGE_OFFSETS = TopStoragesLayout::OFFSETS;

    static constexpr uint64_t ALL_VENUES_MASK = (NUM_VENUES == 64) ? ~0ULL : ((1ULL << NUM_VENUES) - 1);

    static constexpr uint64_t ALL_P64_MASK = []() consteval
    {
        uint64_t m = 0;
        template for (constexpr size_t I : std::views::iota(0uz, NUM_VENUES))
        {
            if constexpr (sizeof(typename Specs...[I]::Price) == 8)
                m |= (1ULL << I);
        }
        return m;
    }();

    static constexpr uint64_t ALL_UNIT_SCALE_MASK = []() consteval
    {
        uint64_t m = 0;
        template for (constexpr size_t I : std::views::iota(0uz, NUM_VENUES))
        {
            if (MULTIPLIERS[I] == 1)
                m |= (1ULL << I);
        }
        return m;
    }();


    alignas(64) static constexpr auto PRICE_STRIDES = make_array<NUM_VENUES,P_CHUNKS,uint32_t>([]<size_t I>() 
    { 
        return sizeof(typename Specs...[I]::Price); 
    });

    alignas(64) static constexpr auto PRICE_SHIFTS = make_array<NUM_VENUES,P_CHUNKS,uint32_t>([]<size_t I>() 
    { 
        return (sizeof(typename Specs...[I]::Price) == 8) ? 3U : 2U; 
    });

    alignas(64) static constexpr auto PRICE_BASE = make_array<NUM_VENUES,P_CHUNKS,uint32_t>([]<size_t I>()
    {
        using Storage = VenueTopStorage<Specs...[I]>;
        return STORAGE_START + STORAGE_OFFSETS[I] + std::meta::offset_of(std::meta::bases_of(^^Storage, std::meta::access_context::unchecked())[0]).bytes;
    });

    alignas(64) static constexpr auto QTY_BASE = make_array<NUM_VENUES,Q_CHUNKS,uint32_t>([]<size_t I>() 
    {
        using Storage = VenueTopStorage<Specs...[I]>;
        return STORAGE_START + STORAGE_OFFSETS[I] + std::meta::offset_of(std::meta::bases_of(^^Storage, std::meta::access_context::unchecked())[1]).bytes;
    });


    template <std::size_t... Is>
    explicit CompositeBook(std::index_sequence<Is...>) noexcept
        : venue_books{VenueBook<Specs...[Is]>(
            get<SharedPool<typename Specs...[Is]::Price>>(venue_pools),
            get<Is>(top_storages))...}
    {
        static_assert(std::meta::offset_of(^^CompositeBook::top_storages).bytes == STORAGE_START);
    }

    static constexpr QtyT adds(QtyT a, QtyT b) noexcept
    {
        return (a > std::numeric_limits<QtyT>::max() - b)
            ? std::numeric_limits<QtyT>::max()
            : static_cast<QtyT>(a + b);
    }

    template <uint32_t VenueIdx>
    void composite_insert(PriceT price, QtyT qty) noexcept
    {
        constexpr uint64_t vbit = uint64_t{1} << VenueIdx;
        auto [pos, found] = top.find(price, comp);
        if (found)
        {
            top.set(
                pos,
                price,
                adds(top.template get<1>(pos), qty),
                top.template get<2>(pos) | vbit);
            return;
        }
        if (pos < MIN_LEVELS)
            top.insert(pos, price, qty, vbit);
    }

    template <uint32_t VenueIdx>
    void composite_update(PriceT price, QtyT old_qty, QtyT new_qty) noexcept
    {
        auto [pos, found] = top.find(price, comp);
        if (!found) [[unlikely]]
            return;

        uint64_t sum = uint64_t{top.template get<1>(pos)} + uint64_t{new_qty} - uint64_t{old_qty};
        top.set(
            pos,
            price,
            static_cast<QtyT>(std::min<uint64_t>(sum, UINT32_MAX)),
            top.template get<2>(pos));
    }

    template <uint32_t VenueIdx>
    void composite_remove(PriceT price, QtyT old_qty) noexcept
    {
        auto [pos, found] = top.find(price, comp);
        if (!found) [[unlikely]]
            return;

        uint64_t vmask = top.template get<2>(pos) & ~(uint64_t{1} << VenueIdx);
        if (vmask == 0) [[unlikely]]
        {
            top.remove(pos);
            merge_top();
        }
        else
            top.set(pos, price, top.template get<1>(pos) - old_qty, vmask);
    }


public:
    CompositeBook(): CompositeBook(std::make_index_sequence<NUM_VENUES>{})
    {
    }

    // ICE on parameter pack
    template <uint32_t VenueIdx>
        requires (VenueIdx < NUM_VENUES)
    using VenuePrice = typename std::tuple_element_t<VenueIdx, std::tuple<Specs...>>::Price;


    template <uint32_t VenueIdx>
    const auto &venue() const { return get<VenueIdx>(venue_books); }
    
    const MergedTop &merged_top() const noexcept { return top; }

    void clear_top() noexcept { top.clear(); }
    void clear() noexcept
    {
        top.clear();
        template for (constexpr size_t I : std::views::iota(0uz, NUM_VENUES))
        {
            get<I>(venue_books).clear();
        }
    }

    template <uint32_t VenueIdx>
    void insert(VenuePrice<VenueIdx> raw_price, QtyT qty)
    {
        get<VenueIdx>(venue_books).insert(raw_price, qty);
        composite_insert<VenueIdx>(static_cast<PriceT>(raw_price) * MULTIPLIERS[VenueIdx], qty);
    }

    template <uint32_t VenueIdx>
    void update(VenuePrice<VenueIdx> raw_price, std::invocable<QtyT &> auto &&fn)
    {
        QtyT old_qty{}, new_qty{};
        get<VenueIdx>(venue_books).update(raw_price, [&](QtyT &q) {
            old_qty = q;
            std::forward<decltype(fn)>(fn)(q);
            new_qty = q;
        });
        composite_update<VenueIdx>(static_cast<PriceT>(raw_price) * MULTIPLIERS[VenueIdx], old_qty, new_qty);
    }

    template <uint32_t VenueIdx>
    void insert_or_update(VenuePrice<VenueIdx> raw_price, std::invocable<QtyT &> auto &&fn)
    {
        QtyT old_qty{}, new_qty{};
        get<VenueIdx>(venue_books).insert_or_update(raw_price, [&](QtyT &q) {
            old_qty = q;
            std::forward<decltype(fn)>(fn)(q);
            new_qty = q;
        });
        const PriceT price = static_cast<PriceT>(raw_price) * MULTIPLIERS[VenueIdx];
        if (old_qty == 0)
            composite_insert<VenueIdx>(price, new_qty);
        else
            composite_update<VenueIdx>(price, old_qty, new_qty);
    }

    template <uint32_t VenueIdx>
    void remove(VenuePrice<VenueIdx> raw_price)
    {
        if (QtyT old_qty = get<VenueIdx>(venue_books).remove(raw_price); old_qty != 0)
            composite_remove<VenueIdx>(static_cast<PriceT>(raw_price) * MULTIPLIERS[VenueIdx], old_qty);
    }


    void merge_top() noexcept
    {
        const uint32_t start_level = top.count();
        [[assume(start_level < MIN_LEVELS)]];

        const auto *base = static_cast<const std::byte *>(static_cast<const void *>(this));
        auto reload_prices = [=]<uint32_t C>(__m512i cur, PMaskT reload, __m512i vidx) -> __m512i
        {
            __m512i gathered;
            if constexpr (sizeof(PriceT) == 8)
            {
                constexpr auto P64 = static_cast<PMaskT>(ALL_P64_MASK >> (C * P_LANES));
                constexpr auto P32 = static_cast<PMaskT>(ALL_VENUES_MASK >> (C * P_LANES)) & ~P64;

                if constexpr (P64 == 0)
                {
                    gathered = PTr::template gather_u32_to_u64<1>(PTr::zero(), reload, vidx, base);
                }
                else if constexpr (P32 == 0)
                {
                    gathered = PTr::template gather_u32_idx<1>(PTr::zero(), reload, vidx, base);
                }
                else
                {
                    auto k64 = _kand_mask8(reload, P64);
                    auto g64 = PTr::template gather_u32_idx<1>(PTr::zero(), k64, vidx, base);
                    auto k32 = _kandn_mask8(P64, reload);
                    auto g32 = PTr::template gather_u32_to_u64<1>(PTr::zero(), k32, vidx, base);
                    gathered = PTr::blend(k64, g32, g64);
                }
            }
            else
            {
                gathered = PTr::template gather_u32_idx<1>(reload, vidx, base);
            }

            constexpr auto VALID_C = static_cast<PMaskT>(ALL_VENUES_MASK >> (C * P_LANES));
            constexpr auto UNIT_C  = static_cast<PMaskT>(ALL_UNIT_SCALE_MASK >> (C * P_LANES));
            if constexpr ((VALID_C & ~UNIT_C) == 0)
                return PTr::blend(reload, cur, gathered);
            else
                return PTr::mullo(cur, reload, gathered, PTr::load(MULTIPLIERS.data() + C * P_LANES));
        };

        auto reload_qtys = [=](__m512i cur, QMaskT reload, __m512i vidx) -> __m512i
        {
            return QTr::template gather_u32_idx<1>(cur, reload, vidx, base);
        };

        auto make_chunk_counts = [=, this]() noexcept
        {
            return ChunkVecs<PriceT>::build([&]<uint32_t c>() noexcept
            {
                auto count_at = [&]<std::size_t L>() noexcept -> uint32_t
                {
                    constexpr uint32_t idx = c * P_LANES + L;
                    if constexpr (L < P_LANES && idx < NUM_VENUES)
                        return std::min<uint32_t>(get<idx>(venue_books).get_top().count(), MIN_LEVELS);
                    else
                        return 0U;
                };
                return [&]<std::size_t... L>(std::index_sequence<L...>) noexcept
                {
                    return Avx512Ops<4>::set(count_at.template operator()<L>()...);
                }(std::make_index_sequence<Q_LANES>{});
            });
        };

        constexpr PriceT WORST = comp(0, 1) ? std::numeric_limits<PriceT>::max() : std::numeric_limits<PriceT>::min();
        auto vworst = PTr::set(WORST);

        auto base_price_idx = ChunkVecs<PriceT>::load(PRICE_BASE);
        auto vprice_shifts  = ChunkVecs<PriceT>::load(PRICE_SHIFTS);
        auto vprice_end     = base_price_idx.add_shifted(make_chunk_counts(), vprice_shifts);
        auto vprice_stride  = ChunkVecs<PriceT>::load(PRICE_STRIDES);
        auto vqty_stride    = QTr::set(sizeof(QtyT));

        auto vprice_idx = base_price_idx;
        auto vqty_idx   = ChunkVecs<QtyT>::load(QTY_BASE);

        if (start_level > 0) [[likely]]
        {
            const PriceT last_price = top.template get<0>(start_level - 1);

            auto venue_start_idx = [=, this]<std::size_t idx>() noexcept -> uint32_t
            {
                if constexpr (idx >= NUM_VENUES)
                    return 0U;
                else
                {
                    using RawPriceT = typename Specs...[idx]::Price;
                    using RawTr     = RegTraits<RawPriceT>;
                    constexpr PriceT RAW_MAX = std::numeric_limits<RawPriceT>::max();
                    auto vlast = RawTr::set(static_cast<RawPriceT>(std::min<PriceT>(last_price, RAW_MAX)));

                    uint32_t start_idx = 0;

                    get<idx>(venue_books).get_top().template for_each_elem<0>([&](auto mask, __m512i reg) noexcept
                    {
                        if constexpr (MULTIPLIERS[idx] != 1)
                            reg = RawTr::mullo(RawTr::zero(), mask, reg, RawTr::set(static_cast<RawPriceT>(MULTIPLIERS[idx])));

                        auto worse = comp(PriceT{0}, PriceT{1}) ? RawTr::cmplt(mask, vlast, reg) : RawTr::cmplt(mask, reg, vlast);
                        start_idx += std::popcount(static_cast<decltype(mask)>(mask & ~worse));
                    });

                    return std::min<uint32_t>(start_idx, MIN_LEVELS);
                }
            };

            auto make_price_starts = [&]() noexcept
            {
                return ChunkVecs<PriceT>::build([&]<uint32_t c>() noexcept
                {
                    return [&]<std::size_t... L>(std::index_sequence<L...>) noexcept
                    {
                        return Avx512Ops<4>::set(
                            venue_start_idx.template operator()<(L < P_LANES) ? (c * P_LANES + L) : NUM_VENUES>()...
                        );
                    }(std::make_index_sequence<Q_LANES>{});
                });
            };

            auto make_qty_starts = [&]() noexcept
            {
                return ChunkVecs<QtyT>::build([&]<uint32_t qc>() noexcept
                {
                    return [&]<std::size_t... L>(std::index_sequence<L...>) noexcept
                    {
                        return Avx512Ops<4>::set(venue_start_idx.template operator()<qc * Q_LANES + L>()...);
                    }(std::make_index_sequence<Q_LANES>{});
                });
            };

            auto vqty_shifts = ChunkVecs<QtyT>::build([]<uint32_t>() noexcept { return IdxTr::set(2U); });
            vprice_idx = base_price_idx.add_shifted(make_price_starts(), vprice_shifts);
            vqty_idx   = vqty_idx.add_shifted(make_qty_starts(), vqty_shifts);
        }

        auto active = vprice_idx.cmplt(ALL_VENUES_MASK, vprice_end);

        auto vprices = ChunkVecs<PriceT>::build([&]<uint32_t c>() noexcept
        {
            return reload_prices.template operator()<c>(vworst, active[c], vprice_idx[c]);
        });

        uint64_t init_active_mask = 0;
        template for (constexpr uint32_t pc : std::views::iota(0U, P_CHUNKS))
            init_active_mask |= (uint64_t{active[pc]} << (pc * P_LANES));

        auto vqtys = ChunkVecs<QtyT>::build([&]<uint32_t qc>() noexcept
        {
            return reload_qtys(QTr::zero(), static_cast<QMaskT>(init_active_mask >> (qc * Q_LANES)), vqty_idx[qc]);
        });

        for (uint32_t level = start_level; ; ++level)
        {
            PMaskT any_active = 0;
            template for (constexpr uint32_t c : std::views::iota(0U, P_CHUNKS))
                any_active |= active[c];

            if (!any_active)
                break;

            auto vbest = vprices[0];
            template for (constexpr uint32_t c : std::views::iota(1U, P_CHUNKS))
                vbest = comp(0, 1) ? PTr::min(vbest, vprices[c]) : PTr::max(vbest, vprices[c]);

            auto vbest_bcast = comp(0, 1) ? PTr::vreduce_min(vbest) : PTr::vreduce_max(vbest);

            // 1. Find winning venues & accumulate matched quantities from current vqtys
            uint64_t venue_mask = 0;
            __m512i vqty_acc    = RegTraits<uint64_t>::zero();

            template for (constexpr uint32_t pc : std::views::iota(0U, P_CHUNKS))
            {
                PMaskT win = PTr::cmpeq(active[pc], vprices[pc], vbest_bcast);
                venue_mask |= (uint64_t{win} << (pc * P_LANES));
            }

            template for (constexpr uint32_t qc : std::views::iota(0U, Q_CHUNKS))
            {
                QMaskT win = static_cast<QMaskT>(venue_mask >> (qc * Q_LANES)); 
                vqty_acc = [&]() noexcept
                {
                    if constexpr (sizeof(QtyT) == 8)
                    {
                        return _mm512_add_epi64(vqty_acc, _mm512_maskz_cvtepu32_epi64(win, _mm512_castsi512_si256(vqtys[qc])));
                    }
                    if constexpr (sizeof(QtyT) == 4)
                    {
                        auto q = _mm512_maskz_mov_epi32(win, vqtys[qc]);
                        auto even = _mm512_and_si512(q, _mm512_set1_epi64(0xFFFFFFFFULL));
                        auto odd = _mm512_srli_epi64(q, 32);
                        return _mm512_add_epi64(vqty_acc, _mm512_add_epi64(even, odd));
                    }
                }();
            }

            auto vtotal_qty = [=]() noexcept -> __m512i
            {
                auto vsum   = RegTraits<uint64_t>::vreduce_add(vqty_acc);
                if constexpr (sizeof(QtyT) == 8)
                {
                    return _mm512_broadcastq_epi64(vsum);
                }
                if constexpr (sizeof(QtyT) == 4)
                {
                    vsum = _mm_min_epu64(vsum, _mm_set1_epi64x(std::numeric_limits<uint32_t>::max()));
                    return _mm512_broadcastd_epi32(vsum);
                }
            }();

            top.set(level, vbest_bcast, vtotal_qty, venue_mask);

            if (level + 1 == MIN_LEVELS)
                break;

            // 2. Advance cursors & gather next prices/qtys for iterations 0..6 only
            template for (constexpr uint32_t pc : std::views::iota(0U, P_CHUNKS))
            {
                if (auto win = static_cast<PMaskT>(venue_mask >> (pc * P_LANES)); win) [[likely]]
                {
                    vprice_idx[pc] = IdxTr::add(vprice_idx[pc], win, vprice_idx[pc], vprice_stride[pc]);
                    active[pc]     = static_cast<PMaskT>(IdxTr::cmplt(active[pc], vprice_idx[pc], vprice_end[pc]));
                    vprices[pc]    = PTr::blend(win & ~active[pc], vprices[pc], vworst);
                    vprices[pc]    = reload_prices.template operator()<pc>(vprices[pc], win & active[pc], vprice_idx[pc]);
                }
            }

            template for (constexpr uint32_t qc : std::views::iota(0U, Q_CHUNKS))
            {
                if (auto win = static_cast<QMaskT>(venue_mask >> (qc * Q_LANES)); win) [[likely]]
                {
                    vqty_idx[qc] = IdxTr::add(vqty_idx[qc], win, vqty_idx[qc], vqty_stride);
                    vqtys[qc]    = reload_qtys(vqtys[qc], win, vqty_idx[qc]);
                }
            }
        }
    }
    
};
