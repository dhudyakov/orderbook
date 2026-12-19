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
    static constexpr uint32_t max_buckets = MAX_BUCKETS;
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

template <uint32_t TOP_SIZE, typename Compare, typename... Specs>
    requires(TOP_SIZE >= 1 && sizeof...(Specs) >= 1 && sizeof...(Specs) <= 64)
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
    static constexpr uint32_t P_CHUNKS   = (NUM_VENUES + P_LANES - 1) / P_LANES;
    static constexpr uint32_t Q_CHUNKS   = (NUM_VENUES + Q_LANES - 1) / Q_LANES;


    static constexpr PriceT TICK_SIZE = static_cast<PriceT>(COMPOSITE_TICK);
    static_assert((uint64_t{TICK_SIZE} << 6) < (1ULL << 52));

    alignas(64) static constexpr auto MULTIPLIERS = make_array<NUM_VENUES, P_CHUNKS, PriceT>([]<size_t I>() 
    { 
        return static_cast<PriceT>(COMPOSITE_TICK / Specs...[I]::tick_size); 
    });



private:
    using PTr = RegTraits<PriceT>;
    using QTr = RegTraits<QtyT>;
    using IdxTr = RegTraits<uint32_t>;
    using PMaskT = typename PTr::MaskT;
    using QMaskT = typename QTr::MaskT;

    static constexpr Compare comp{};

    static constexpr uint32_t MIN_REFILL = (TOP_SIZE > 1) ? (TOP_SIZE - 1) : 1;

    template <typename VenuePriceT>
    static constexpr uint32_t TOTAL_BUCKETS_FOR = std::bit_ceil(std::max(
        ((std::same_as<typename Specs::Price, VenuePriceT> ? Specs::max_buckets : 0U) + ...),
        32U));

    template <typename VenuePriceT>
    using SharedPool = BucketPool<VenuePriceT, QtyT, TOTAL_BUCKETS_FOR<VenuePriceT>>;
    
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
    static constexpr uint32_t VENUE_MAX_SPILL = SpillBook<
        typename Spec::Price,
        Spec::tick_size,
        QtyT,
        TOTAL_BUCKETS_FOR<typename Spec::Price>,
        Compare>::BATCH_LANES;

    template <typename Spec>
    static constexpr uint32_t VENUE_TOP_CAP = []() consteval
    {
        constexpr uint32_t lanes = RegTraits<typename Spec::Price>::LANES;
        return ((TOP_SIZE + VENUE_MAX_SPILL<Spec> + lanes - 1) / lanes) * lanes;
    }();

    template <typename Spec, ptrdiff_t TOP_OFFSET = 0>
    using VenueOffsetBook = OffsetBook<
        typename Spec::Price,
        Spec::tick_size,
        TOP_OFFSET,
        QtyT,
        VENUE_TOP_CAP<Spec>,
        TOTAL_BUCKETS_FOR<typename Spec::Price>,
        Compare,
        VENUE_MAX_SPILL<Spec>,
        MIN_REFILL>;
        
    template <typename Spec>
    using VenueTopStorage = MaskedArrayStorage<VENUE_TOP_CAP<Spec>, typename Spec::Price, QtyT>;
    
    using TopStoragesLayout = StructTuple<VenueTopStorage<Specs>...>;
    using TopStoragesStruct = typename TopStoragesLayout::Type;
    using UnboundBooksLayout = StructTuple<VenueOffsetBook<Specs, 0>...>;
    using SectionLayout = StructTuple<VenuePoolsTuple, typename UnboundBooksLayout::Type, TopStoragesStruct>;
    
    static constexpr auto BOOKS_START = SectionLayout::OFFSETS[1];
    static constexpr auto STORAGE_START = SectionLayout::OFFSETS[2];
    static constexpr auto BOOK_OFFSETS = UnboundBooksLayout::OFFSETS;
    static constexpr auto STORAGE_OFFSETS = TopStoragesLayout::OFFSETS;

    template <size_t I>
    static constexpr ptrdiff_t VENUE_TOP_OFFSET = (STORAGE_START + STORAGE_OFFSETS[I]) - (BOOKS_START + BOOK_OFFSETS[I]);

    template <size_t I>
    using VenueBookAt = VenueOffsetBook<Specs...[I], VENUE_TOP_OFFSET<I>>;

    static consteval std::meta::info make_books_tuple()
    {
        std::vector<std::meta::info> books;
        for (size_t i = 0; i < NUM_VENUES; ++i)
            books.push_back(std::meta::dealias(std::meta::substitute(^^VenueBookAt, {std::meta::reflect_constant(i)})));
        return std::meta::substitute(^^PackedStruct, books);
    }

    using VenueBooksTuple = typename [: make_books_tuple() :];

    template <typename ElemT>
    struct ChunkVecs
    {
        static constexpr uint32_t W = sizeof(__m512i) / sizeof(ElemT);
        static constexpr uint32_t CHUNKS = (NUM_VENUES + W - 1) / W;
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
            return build<std::array<MaskT, CHUNKS>>([&]<uint32_t c>() noexcept
            {
                auto mask = static_cast<MaskT>(valid >> (c * W));
                return static_cast<MaskT>(IdxTr::cmplt(mask, v[c], end[c]));
            });
        }
    };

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

    VenuePoolsTuple venue_pools;
    VenueBooksTuple venue_books;
    TopStoragesStruct top_storages;

    template <std::size_t... Is>
    explicit CompositeBook(std::index_sequence<Is...>) noexcept
        : venue_books{VenueBookAt<Is>(get<SharedPool<typename Specs...[Is]::Price>>(venue_pools))...}
    {
        static_assert(std::meta::offset_of(^^CompositeBook::venue_books).bytes == BOOKS_START);
        static_assert(std::meta::offset_of(^^CompositeBook::top_storages).bytes == STORAGE_START);
        static_assert(((VenueBookAt<Is>::TOP_OFFSET == VENUE_TOP_OFFSET<Is>) && ...));
    }

public:
    using MergedTop = MaskedArray<TOP_SIZE, PriceT, QtyT, uint64_t>;

    CompositeBook(): CompositeBook(std::make_index_sequence<NUM_VENUES>{})
    {
    }
    
    // ICE on parameter pack
    template <uint32_t VenueIdx>
        requires (VenueIdx < NUM_VENUES)
    using VenuePrice = typename std::tuple_element_t<VenueIdx, std::tuple<Specs...>>::Price;


    template <uint32_t VenueIdx>
    const auto &venue() const { return get<VenueIdx>(venue_books); }

    template <uint32_t VenueIdx>
    void insert(VenuePrice<VenueIdx> price, QtyT qty)
    {
        get<VenueIdx>(venue_books).insert(price, qty);
    }

    template <uint32_t VenueIdx>
    void update(VenuePrice<VenueIdx> price, std::invocable<QtyT &> auto &&fn)
    {
        get<VenueIdx>(venue_books).update(price, std::forward<decltype(fn)>(fn));
    }

    template <uint32_t VenueIdx>
    void insert_or_update(VenuePrice<VenueIdx> price, std::invocable<QtyT &> auto &&fn)
    {
        get<VenueIdx>(venue_books).insert_or_update(price, std::forward<decltype(fn)>(fn));
    }

    template <uint32_t VenueIdx>
    void remove(VenuePrice<VenueIdx> price)
    {
        get<VenueIdx>(venue_books).remove(price);
    }

    MergedTop merge_top() const noexcept
    {
        const auto *base = static_cast<const std::byte *>(static_cast<const void *>(this));
        auto reload_prices = [&]<uint32_t C>(__m512i cur, PMaskT reload, __m512i vidx) -> __m512i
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

            constexpr auto VALID_C = static_cast<PMaskT >(ALL_VENUES_MASK >> (C * P_LANES));
            constexpr auto UNIT_C  = static_cast<PMaskT >(ALL_UNIT_SCALE_MASK >> (C * P_LANES));
            if constexpr ((VALID_C & ~UNIT_C) == 0)
                return PTr::blend(reload, cur, gathered);
            else
                return PTr::mullo(cur, reload, gathered, PTr::load(MULTIPLIERS.data() + C * P_LANES));
        };

        auto reload_qtys = [&](__m512i cur, QMaskT reload, __m512i vidx) -> __m512i
        {
            return QTr::template gather_u32_idx<1>(cur, reload, vidx, base);
        };
        
        auto make_chunk_counts = [&]() noexcept
        {
            return ChunkVecs<PriceT>::build([&]<uint32_t c>() noexcept
            {
                auto count_at = [&]<std::size_t L>() noexcept -> uint32_t
                {
                    constexpr uint32_t idx = c * P_LANES + L;
                    if constexpr (L < P_LANES && idx < NUM_VENUES)
                        return std::min<uint32_t>(get<idx>(venue_books).get_top().count(), TOP_SIZE);
                    else
                        return 0U;
                };
                return [&]<std::size_t... L>(std::index_sequence<L...>) noexcept
                {
                    return _mm512_set_epi32(count_at.template operator()<Q_LANES - 1 - L>()...);
                }(std::make_index_sequence<Q_LANES>{});
            });
        };


        constexpr PriceT WORST = comp(0, 1) ? std::numeric_limits<PriceT>::max() : std::numeric_limits<PriceT>::min();
        auto vworst = PTr::set(WORST);
        
        auto vprice_idx = ChunkVecs<PriceT>::load(PRICE_BASE);
        auto vqty_idx = ChunkVecs<QtyT>::load(QTY_BASE);
        auto vprice_stride = ChunkVecs<PriceT>::load(PRICE_STRIDES);
        auto vprice_end = vprice_idx.add_shifted(make_chunk_counts(), ChunkVecs<PriceT>::load(PRICE_SHIFTS));
        auto vqty_stride = QTr::set(sizeof(QtyT));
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


        [[indeterminate]] MergedTop out;

        for ([[maybe_unused]] uint32_t level : std::views::iota(0U, TOP_SIZE)) 
        {
            PMaskT any_active = 0;
            template for (constexpr uint32_t c : std::views::iota(0U, P_CHUNKS))
                any_active |= active[c];

            if (!any_active)
                break;

            auto vbest = vprices[0];
            template for (constexpr uint32_t c : std::views::iota(1U, P_CHUNKS))
                vbest = comp(0, 1) ? PTr::min(vbest, vprices[c]) : PTr::max(vbest, vprices[c]);

            PriceT best_p = comp(0, 1) ? PTr::reduce_min(vbest) : PTr::reduce_max(vbest);
            auto vbest_bcast = PTr::set(best_p);

            // Pass 1: Price chunks (find winners, build venue_mask, advance & reload prices)
            uint64_t venue_mask = 0;
            template for (constexpr uint32_t pc : std::views::iota(0U, P_CHUNKS))
            {
                if (PMaskT win = PTr::cmpeq(active[pc], vprices[pc], vbest_bcast); win)
                {
                    venue_mask |= (uint64_t{win} << (pc * P_LANES));
                    vprice_idx[pc] = IdxTr::add(vprice_idx[pc], win, vprice_idx[pc], vprice_stride[pc]);
                    active[pc]     = static_cast<PMaskT>(IdxTr::cmplt(active[pc], vprice_idx[pc], vprice_end[pc]));
                    vprices[pc]    = PTr::blend(win & ~active[pc], vprices[pc], vworst);
                    vprices[pc]    = reload_prices.template operator()<pc>(vprices[pc], win & active[pc], vprice_idx[pc]);
                }
            }

            // Pass 2: Quantity chunks (accumulate qtys, advance & reload qtys)
            __m512i vqty_acc = RegTraits<uint64_t>::zero();
            template for (constexpr uint32_t qc : std::views::iota(0U, Q_CHUNKS))
            {
                if (auto win = static_cast<QMaskT>(venue_mask >> (qc * Q_LANES)); win)
                {
                    vqty_acc     = QTr::widen_u32_and_add(vqty_acc, win, vqtys[qc]);
                    vqty_idx[qc] = IdxTr::add(vqty_idx[qc], win, vqty_idx[qc], vqty_stride);
                    vqtys[qc]    = reload_qtys(vqtys[qc], win, vqty_idx[qc]);
                }
            }

            QtyT total_qty = static_cast<QtyT>(std::min<uint64_t>(RegTraits<uint64_t>::reduce_add(vqty_acc), std::numeric_limits<QtyT>::max()));
            out.set(level, best_p, total_qty, venue_mask);
        }
        
        return out;
    }
    
};
