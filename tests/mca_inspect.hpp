#pragma once

#include <utility>
#include <functional>
#include "../block_heap.hpp"
#include "../hash_map.hpp"
#include "../spill_book.hpp"
#include "../book.hpp"
#include "../object_pool.hpp"
#include "../level2_book_builder.hpp"
#include "../level3_book_builder.hpp"
#include "../composite_book.hpp"

using TopArray = MaskedArray<24, uint64_t, QuoteData64>;

using TestPool    = BucketPool<4096, uint64_t, QuoteData64>;
using TestSpill   = SpillBook<TestPool, 1, std::less<>>;
using InspectBook = Book<TestPool, 1, 16, std::less<void>>; // MIN_LEVELS = 16 -> TOP_CAPACITY = 24

using InspectL3Book = Level3BookBuilder<
    uint64_t,
    1ULL,
    uint64_t,
    uint32_t,
    void,
    UINT64_MAX,
    UINT64_MAX - 1,
    16, 
    4096, 
    65536>;

struct InspectOrderMeta
{
    uint32_t trader_id = 0;
    uint32_t flags     = 0;
};

static_assert(ColumnElem<InspectOrderMeta>);

using InspectL3MetaBook = Level3BookBuilder<
    uint64_t,
    1ULL,
    uint64_t,
    uint32_t,
    InspectOrderMeta,
    UINT64_MAX,
    UINT64_MAX - 1,
    16, 
    4096, 
    65536>;

[[gnu::noinline,gnu::flatten]]
std::pair<uint32_t, bool> inspect_top_lower_bound(const TopArray &top, uint64_t price) noexcept
{
    return top.find<0>(price, std::less<>{});
}

[[gnu::noinline,gnu::flatten]]
void inspect_top_insert(TopArray &top, uint32_t pos, uint64_t price, QuoteData64 data) noexcept
{
    top.insert(pos, price, data);
}

[[gnu::noinline,gnu::flatten]]
void inspect_top_remove(TopArray &top, uint32_t pos) noexcept
{
    top.remove(pos);
}


[[gnu::noinline,gnu::flatten]]
void inspect_top_gather_to(const TopArray &src, TopArray &dst, uint64_t mask) noexcept
{
    src.gather_to(dst, 0, mask);
}

[[gnu::noinline,gnu::flatten]]
void inspect_top_self_compact(TopArray &arr, uint64_t mask) noexcept
{
    arr.gather_to(arr, 0, mask);
}

[[gnu::noinline,gnu::flatten]]
void inspect_top_scatter_to_1col(MaskedArray<64, QuoteData64> &dst, TopArray &src, uint32_t count, __m512i vidx32, uint64_t slot_bits) noexcept
{
    src.scatter_to<1>(dst, 0, count, vidx32, slot_bits);
}

[[gnu::noinline,gnu::flatten]]
void inspect_top_scatter_to(const TopArray &src, MaskedArray<64, uint64_t, QuoteData64> &dst, uint32_t count, __m512i vidx32, uint64_t slot_bits) noexcept
{
    src.scatter_to(dst, 0, count, vidx32, slot_bits);
}

[[gnu::noinline,gnu::flatten]]
void inspect_spill_add_level(TestSpill &spill, uint64_t price, QuoteData64 data) noexcept
{
    spill.add_level(price, data);
}

[[gnu::noinline,gnu::flatten]]
void inspect_spill_update_level(TestSpill &spill, uint64_t price, uint64_t delta_qty) noexcept
{
    spill.update_level(price, [&](QuoteData64 &q) noexcept
    {
        q.qty += delta_qty;
        return q.qty > 0;
    });
}

[[gnu::noinline, gnu::flatten]]
void inspect_spill_remove_level(TestSpill &spill, uint64_t price)
{
    spill.remove_level(price);
}

[[gnu::noinline,gnu::flatten]]
uint32_t inspect_spill_pop_front(TestSpill &spill, TopArray &dst, uint32_t dst_offset, uint32_t max_count) noexcept
{
    return spill.pop_front(dst, dst_offset, max_count);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_spill_push_front(TestSpill &spill, uint64_t bucket_id, TopArray &top, uint32_t offset, uint32_t count) noexcept
{
    spill.push_front(bucket_id, top, offset, count);
}


[[gnu::noinline, gnu::flatten]]
void inspect_book_insert(InspectBook &book, uint64_t price, QuoteData64 data)
{
    book.insert(price, data);
}

[[gnu::noinline, gnu::flatten]]
void inspect_book_update(InspectBook &book, uint64_t price, uint32_t delta)
{
    book.update(price, [delta](QuoteData64 &d) { d.qty += delta; });
}

[[gnu::noinline, gnu::flatten]]
void inspect_book_remove(InspectBook &book, uint64_t price)
{
    book.remove(price);
}

[[gnu::noinline,gnu::flatten]]
void inspect_l3_bid_add(InspectL3Book &book, uint64_t id, uint64_t price, uint32_t qty)
{ 
    book.on_bid_add(id, price, qty);
}

[[gnu::noinline,gnu::flatten]]
void inspect_l3_ask_cancel(InspectL3Book &book, uint64_t id, uint64_t price)
{
    book.on_ask_cancel(id, price);
}

[[gnu::noinline,gnu::flatten]]
void inspect_l3_modify(InspectL3Book &book, uint64_t id, uint32_t new_qty)
{
    book.on_modify(id, [&](uint32_t &qty) { qty = new_qty; });
}

[[gnu::noinline,gnu::flatten]]
uint64_t inspect_l3_sweep_level(const InspectL3Book &book, const Level3Queue &q)
{
    uint64_t sum = 0;
    book.for_each_order(q, [&](uint64_t, uint32_t qty) { sum += qty; });
    return sum;
}

[[gnu::noinline,gnu::flatten]]
uint32_t inspect_l3_submit_bid(InspectL3Book &book, uint64_t limit_price, uint64_t id, uint32_t qty)
{
    uint32_t filled_qty = 0;
    return book.submit_bid(id, limit_price, qty, [&](uint64_t, uint64_t, uint32_t fill) { filled_qty += fill; });
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l3_meta_bid_add(InspectL3MetaBook &book, uint64_t id, uint64_t price, uint32_t qty, InspectOrderMeta meta)
{
    book.on_bid_add(id, price, qty, meta);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l3_meta_ask_cancel(InspectL3MetaBook &book, uint64_t id, uint64_t price)
{
    book.on_ask_cancel(id, price);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l3_meta_modify(InspectL3MetaBook &book, uint64_t id, uint32_t new_qty, uint32_t new_flags)
{
    book.on_modify(id, [&](uint32_t &qty, InspectOrderMeta &meta)
    {
        qty        = new_qty;
        meta.flags = new_flags;
    });
}

[[gnu::noinline, gnu::flatten, gnu::used]]
uint64_t inspect_l3_meta_sweep_level(const InspectL3MetaBook &book, const Level3Queue &q)
{
    uint64_t sum = 0;
    book.for_each_order(q, [&](uint64_t, uint32_t qty, const InspectOrderMeta &meta) 
    { 
        sum += qty + meta.flags; 
    });
    return sum;
}

[[gnu::noinline, gnu::flatten, gnu::used]]
uint32_t inspect_l3_meta_submit_bid(InspectL3MetaBook &book, uint64_t limit_price, uint64_t id, uint32_t qty, InspectOrderMeta meta)
{
    uint32_t filled_qty = 0;
    uint32_t rem = book.submit_bid(id, limit_price, qty, [&](uint64_t, uint64_t, uint32_t fill, const InspectOrderMeta &m) 
    { 
        filled_qty += fill + m.flags; 
    }, meta);
    return rem + filled_qty;
}

[[gnu::noinline,gnu::flatten]] 
uint32_t inspect_l3_submit_bid_prorata(InspectL3Book &book, uint64_t order_id, uint64_t limit_price, uint32_t qty, uint64_t &fill_sink)
{
    return book.submit_bid_prorata(order_id, limit_price, qty, [&](uint64_t p, uint64_t id, uint32_t q)
    {
        fill_sink += p + id + q;
    });
}


using InspectCompositeMixed3 = CompositeBook<
    8,
    4096, 
    std::less<>,
    VenueSpec<uint32_t, 100>,
    VenueSpec<uint32_t, 10'000>,
    VenueSpec<uint64_t, 10'000'000ULL>>;

using InspectComposite8 = CompositeBook<
    8,
    4096, 
    std::less<>,
    VenueSpec<uint64_t, 100ULL>,
    VenueSpec<uint64_t, 100ULL>,
    VenueSpec<uint64_t, 100ULL>,
    VenueSpec<uint64_t, 100ULL>,
    VenueSpec<uint64_t, 100ULL>,
    VenueSpec<uint64_t, 100ULL>,
    VenueSpec<uint64_t, 100ULL>,
    VenueSpec<uint64_t, 100ULL>>;

using InspectComposite10 = CompositeBook<
    8,
    4096, 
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
    VenueSpec<uint64_t, 100ULL>>;

[[gnu::noinline]]
InspectCompositeMixed3::MergedTop inspect_composite_merge_mixed3(const InspectCompositeMixed3 &cb)
{
    return cb.merge_top();
}

[[gnu::noinline]]
InspectComposite8::MergedTop inspect_composite_merge_8(const InspectComposite8 &cb)
{
    return cb.merge_top();
}

[[gnu::noinline]]
InspectComposite10::MergedTop inspect_composite_merge_10(const InspectComposite10 &cb)
{
    return cb.merge_top();
}
