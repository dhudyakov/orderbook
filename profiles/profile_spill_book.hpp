#pragma once

#include <cstdint>
#include <functional>

#include "../spill_book.hpp"
#include "profile_common.hpp"

namespace prof_spill_book
{

template <typename PriceT, PriceT TICK_SIZE, typename LevelData, typename Compare = std::less<>>
inline void profile_sb_suite()
{
    using Pool = BucketPool<512, PriceT, LevelData>;
    using Book = SpillBook<Pool, TICK_SIZE, Compare>;

    auto make_data = [](uint32_t seed) noexcept -> LevelData
    {
        if constexpr (sizeof(LevelData) == 4)
            return QuoteData32{seed};
        else
            return QuoteData64{seed, 1 + (seed % 7)};
    };

    auto populate = [&](Book &book)
    {
        book.clear();
        for (uint32_t b = 10; b < 138; ++b)
        {
            PriceT base = static_cast<PriceT>((b << 6) * TICK_SIZE);
            for (uint32_t s = 0; s < 24; ++s)
                book.add_level(static_cast<PriceT>(base + (s * 2) * TICK_SIZE), make_data(b * 64 + s));
        }
    };

    // 1. add_level (existing bucket — bitmap set + slot store)
    {
        static Pool pool;
        static Book book(pool);
        populate(book);
        const PriceT target_p = static_cast<PriceT>(((20 << 6) + 51) * TICK_SIZE);
        const LevelData val = make_data(999);
        trace_run<"add_level_existing">(book, [&](auto &b) { b.add_level(target_p, val); });
    }

    // 2. add_level (new bucket — Slab::allocate + HashMap::insert + BlockHeap::push)
    {
        static Pool pool;
        static Book book(pool);
        populate(book);
        const PriceT new_bucket_p = static_cast<PriceT>(((5 << 6) + 12) * TICK_SIZE);
        const LevelData val = make_data(888);
        trace_run<"add_level_new_bucket">(book, [&](auto &b) { b.add_level(new_bucket_p, val); });
    }

    // 3. update_level (in-place mutation on existing slot)
    {
        static Pool pool;
        static Book book(pool);
        populate(book);
        const PriceT target_p = static_cast<PriceT>(((20 << 6) + 4) * TICK_SIZE);
        trace_run<"update_level">(book, [&](auto &b)
        {
            b.update_level(target_p, [](LevelData &cur) noexcept { cur.qty += 10; });
        });
    }

    // 4. insert_or_update_level (existing slot hit)
    {
        static Pool pool;
        static Book book(pool);
        populate(book);
        const PriceT target_p = static_cast<PriceT>(((20 << 6) + 8) * TICK_SIZE);
        trace_run<"insert_or_update_hit">(book, [&](auto &b)
        {
            b.insert_or_update_level(target_p, [](LevelData &cur) noexcept { cur.qty += 10; });
        });
    }

    // 5. insert_or_update_level (missing slot inside existing bucket)
    {
        static Pool pool;
        static Book book(pool);
        populate(book);
        const PriceT target_p = static_cast<PriceT>(((20 << 6) + 53) * TICK_SIZE);
        trace_run<"insert_or_update_miss_slot">(book, [&](auto &b)
        {
            b.insert_or_update_level(target_p, [](LevelData &cur) noexcept { cur.qty = 50; });
        });
    }

    // 6. remove_level (non-empty bucket — bitmap clear only)
    {
        static Pool pool;
        static Book book(pool);
        populate(book);
        const PriceT target_p = static_cast<PriceT>(((25 << 6) + 4) * TICK_SIZE);
        trace_run<"remove_level_nonempty">(book, [&](auto &b) { b.remove_level(target_p); });
    }

    // 7. remove_level (last slot in bucket — BlockHeap::remove + HashMap::erase + Slab::deallocate)
    {
        static Pool pool;
        static Book book(pool);
        populate(book);
        const PriceT solo_p = static_cast<PriceT>(((300 << 6) + 7) * TICK_SIZE);
        book.add_level(solo_p, make_data(444));
        trace_run<"remove_level_empty_bucket">(book, [&](auto &b) { b.remove_level(solo_p); });
    }

    // 8. push_front (full BATCH_LANES batch into new front bucket)
    {
        static Pool pool;
        static Book book(pool);
        populate(book);
        static MaskedArray<32, PriceT, LevelData> src;
        src.clear();
        const PriceT front_base = static_cast<PriceT>((2 << 6) * TICK_SIZE);
        for (uint32_t k = 0; k < Book::BATCH_LANES; ++k)
            src.set(k, static_cast<PriceT>(front_base + (k * 3) * TICK_SIZE), make_data(500 + k));

        trace_run<"push_front_batch">(book, [&](auto &b)
        {
            b.push_front(front_base, src, 0, Book::BATCH_LANES);
        });
    }

    // 9. push_front (full BATCH_LANES batch merging into existing front bucket)
    {
        static Pool pool;
        static Book book(pool);
        populate(book);
        const PriceT front_base = static_cast<PriceT>((2 << 6) * TICK_SIZE);
        book.add_level(static_cast<PriceT>(front_base + 63 * TICK_SIZE), make_data(599));
        static MaskedArray<32, PriceT, LevelData> src;
        src.clear();
        for (uint32_t k = 0; k < Book::BATCH_LANES; ++k)
            src.set(k, static_cast<PriceT>(front_base + (k * 3) * TICK_SIZE), make_data(500 + k));

        trace_run<"push_front_merge">(book, [&](auto &b)
        {
            b.push_front(front_base, src, 0, Book::BATCH_LANES);
        });
    }

    // 10. pop_front (fast path — 24 levels in front bucket, leaves 16 or 8 active, no teardown)
    {
        static Pool pool;
        static Book book(pool);
        populate(book);
        static MaskedArray<32, PriceT, LevelData> dst;
        dst.clear();

        [[gnu::used]] static uint32_t popped_cnt{};
        trace_run<"pop_front_nonempty">(book, [&](auto &b)
        {
            popped_cnt = b.pop_front(dst, 0, Book::BATCH_LANES);
        });
    }

    // 11. pop_front (slow path — drains last batch in front bucket, triggers heap.pop + map.erase + pool.deallocate)
    {
        static Pool pool;
        static Book book(pool);
        populate(book);
        static MaskedArray<32, PriceT, LevelData> src;
        static MaskedArray<32, PriceT, LevelData> dst;
        src.clear();
        dst.clear();
        const PriceT front_base = static_cast<PriceT>((2 << 6) * TICK_SIZE);
        for (uint32_t k = 0; k < Book::BATCH_LANES; ++k)
            src.set(k, static_cast<PriceT>(front_base + (k * 3) * TICK_SIZE), make_data(600 + k));
        book.push_front(front_base, src, 0, Book::BATCH_LANES);

        [[gnu::used]] static uint32_t popped_cnt{};
        trace_run<"pop_front_drain">(book, [&](auto &b)
        {
            popped_cnt = b.pop_front(dst, 0, Book::BATCH_LANES);
        });
    }
}

} // namespace prof_spill_book

inline void profile_spill_book()
{
    using namespace prof_spill_book;
    profile_sb_suite<uint64_t, 1, QuoteData64, std::less<>>();
    profile_sb_suite<uint64_t, 100, QuoteData64, std::less<>>();
    profile_sb_suite<uint32_t, 100, QuoteData32, std::less<>>();
}
