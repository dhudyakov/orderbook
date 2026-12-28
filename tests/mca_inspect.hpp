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
using TopArrayU32 = MaskedArray<32, uint32_t, uint32_t>;
using MergedTop8  = MaskedArray<8, uint64_t, uint32_t, uint64_t>;

// --- TopArray (24 levels: u64 price, QuoteData64 — 3 ZMM registers) ---
[[gnu::noinline, gnu::flatten]]
std::pair<uint32_t, bool> inspect_top_lower_bound(const TopArray &top, uint64_t price) noexcept
{
    return top.find<0>(price, std::less<>{});
}

[[gnu::noinline, gnu::flatten]]
void inspect_top_insert(TopArray &top, uint32_t pos, uint64_t price, QuoteData64 data) noexcept
{
    top.insert(pos, price, data);
}

[[gnu::noinline, gnu::flatten]]
void inspect_top_remove(TopArray &top, uint32_t pos) noexcept
{
    top.remove(pos);
}

[[gnu::noinline, gnu::flatten]]
void inspect_top_gather_to(const TopArray &src, TopArray &dst, uint64_t mask) noexcept
{
    src.gather_to(dst, 0, mask);
}

[[gnu::noinline, gnu::flatten]]
void inspect_top_self_compact(TopArray &arr, uint64_t mask) noexcept
{
    arr.gather_to(arr, 0, mask);
}

[[gnu::noinline, gnu::flatten]]
void inspect_top_scatter_to_1col(MaskedArray<64, QuoteData64> &dst, TopArray &src, uint32_t count, __m512i vidx32, uint64_t slot_bits) noexcept
{
    src.scatter_to<1>(dst, 0, count, vidx32, slot_bits);
}

[[gnu::noinline, gnu::flatten]]
void inspect_top_scatter_to(const TopArray &src, MaskedArray<64, uint64_t, QuoteData64> &dst, uint32_t count, __m512i vidx32, uint64_t slot_bits) noexcept
{
    src.scatter_to(dst, 0, count, vidx32, slot_bits);
}

// --- TopArrayU32 (32 levels: u32 price, u32 qty — 2 ZMM registers) ---
[[gnu::noinline, gnu::flatten]]
std::pair<uint32_t, bool> inspect_top_u32_find(const TopArrayU32 &top, uint32_t price) noexcept
{
    return top.find<0>(price, std::less<>{});
}

[[gnu::noinline, gnu::flatten]]
void inspect_top_u32_insert(TopArrayU32 &top, uint32_t pos, uint32_t price, uint32_t qty) noexcept
{
    top.insert(pos, price, qty);
}

[[gnu::noinline, gnu::flatten]]
void inspect_top_u32_remove(TopArrayU32 &top, uint32_t pos) noexcept
{
    top.remove(pos);
}

// --- MergedTop8 (8 levels: u64 price, u32 qty, u64 vmask — 1 ZMM register x 3 columns) ---
[[gnu::noinline, gnu::flatten]]
std::pair<uint32_t, bool> inspect_merged8_find(const MergedTop8 &top, uint64_t price) noexcept
{
    return top.find<0>(price, std::less<>{});
}

[[gnu::noinline, gnu::flatten]]
void inspect_merged8_insert(MergedTop8 &top, uint32_t pos, uint64_t price, uint32_t qty, uint64_t vmask) noexcept
{
    top.insert(pos, price, qty, vmask);
}

[[gnu::noinline, gnu::flatten]]
void inspect_merged8_remove(MergedTop8 &top, uint32_t pos) noexcept
{
    top.remove(pos);
}


using InspectHashMap = SimdBucketHashMap<uint64_t, uint64_t, 65536, UINT64_MAX>;

[[gnu::noinline, gnu::flatten, gnu::used]]
uint64_t inspect_hashmap_find(const InspectHashMap &m, uint64_t key) noexcept
{
    uint64_t out = 0;
    m.find(key, [&](uint64_t v) noexcept { out = v; });
    return out;
}

[[gnu::noinline, gnu::flatten, gnu::used]]
uint64_t inspect_hashmap_insert(InspectHashMap &m, uint64_t key, uint64_t val) noexcept
{
    return m.insert(key, val);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
bool inspect_hashmap_erase(InspectHashMap &m, uint64_t key) noexcept
{
    return m.erase(key);
}

using InspectHashMap32        = SimdBucketHashMap<uint32_t, uint64_t, 65536, UINT32_MAX>;

[[gnu::noinline, gnu::flatten, gnu::used]]
uint64_t inspect_hashmap32_find(const InspectHashMap32 &m, uint32_t key) noexcept
{
    uint64_t out = 0;
    m.find(key, [&](uint64_t v) noexcept { out = v; });
    return out;
}


[[gnu::noinline, gnu::flatten, gnu::used]]
uint32_t inspect_hashmap32_insert(InspectHashMap32 &m, uint32_t key, uint32_t val) noexcept
{
    return m.insert(key, val);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
bool inspect_hashmap32_erase(InspectHashMap32 &m, uint32_t key) noexcept
{
    return m.erase(key);
}

struct NonSimdVal { uint64_t a, b; };

using InspectHashMapNonSimdVal = SimdBucketHashMap<uint32_t, NonSimdVal, 65536, UINT32_MAX>;

[[gnu::noinline, gnu::flatten, gnu::used]]
NonSimdVal inspect_hashmap_nonsimd_insert(InspectHashMapNonSimdVal &m, uint32_t key, NonSimdVal val) noexcept
{
    return m.insert(key, val);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
bool inspect_hashmap_nonsimd_erase(InspectHashMapNonSimdVal &m, uint32_t key) noexcept
{
    return m.erase(key);
}

using InspectSlab = Slab<int, uint64_t, 65536>;

[[gnu::noinline, gnu::flatten, gnu::used]]
uint32_t inspect_slab_alloc(InspectSlab &s) noexcept
{
    return s.allocate();
}

[[gnu::noinline, gnu::flatten, gnu::used]]
bool inspect_slab_free(InspectSlab &s, uint32_t idx) noexcept
{
    return s.deallocate(idx);
}

using InspectHeap64 = BlockHeap<uint64_t, 4096>;
using InspectHeap32 = BlockHeap<uint32_t, 4096>;

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_heap64_push(InspectHeap64 &h, uint64_t k) noexcept
{
    h.push(k, [](uint64_t, uint32_t) noexcept {});
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_heap64_push_front(InspectHeap64 &h, uint64_t k) noexcept
{
    h.push_front(k, [](uint64_t, uint32_t) noexcept {});
}

[[gnu::noinline, gnu::flatten, gnu::used]]
uint64_t inspect_heap64_pop(InspectHeap64 &h) noexcept
{
    return h.pop([](uint64_t, uint32_t) noexcept {});
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_heap64_remove(InspectHeap64 &h, uint32_t pos) noexcept
{
    h.remove(pos, [](uint64_t, uint32_t) noexcept {});
}

[[gnu::noinline, gnu::flatten, gnu::used]]
uint32_t inspect_heap32_pop(InspectHeap32 &h) noexcept
{
    return h.pop([](uint32_t, uint32_t) noexcept {});
}


using TestPool    = BucketPool<4096, uint64_t, QuoteData64>;
using TestSpill   = SpillBook<TestPool, 1, std::less<>>;
using TestPoolU32  = BucketPool<4096, uint32_t, uint32_t>;
using TestSpillU32 = SpillBook<TestPoolU32, 1, std::less<>>;


[[gnu::noinline,gnu::flatten]]
void inspect_spill_add_level(TestSpill &spill, uint64_t price, QuoteData64 data) noexcept
{
    spill.add_level(price, data);
}

[[gnu::noinline,gnu::flatten]]
void inspect_spill_update_level(TestSpill &spill, uint64_t price, uint64_t delta_qty) noexcept
{
    spill.update_level(price, [delta_qty](QuoteData64 &q) noexcept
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
void inspect_spill_u32_add_level(TestSpillU32 &spill, uint32_t price, uint32_t qty) noexcept
{
    spill.add_level(price, qty);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_spill_u32_update_level(TestSpillU32 &spill, uint32_t price, uint32_t delta_qty) noexcept
{
    spill.update_level(price, [delta_qty](uint32_t &q) noexcept
    {
        q += delta_qty;
        return q > 0;
    });
}

[[gnu::noinline, gnu::flatten]]
void inspect_spill_u32_remove_level(TestSpillU32 &spill, uint32_t price) noexcept
{
    spill.remove_level(price);
}


using InspectBook    = Book<TestPool, 1, 16, std::less<void>>;    // MIN_LEVELS = 16 -> TOP_CAPACITY = 24
using InspectBookU32 = Book<TestPoolU32, 1, 24, std::less<void>>; // MIN_LEVELS = 24 -> TOP_CAPACITY = 32
using InspectL2Book    = Level2BookBuilder<uint64_t, 1, 16, 4096>; // MIN_LEVELS = 16 -> TOP_CAPACITY = 24
using InspectL2BookU32 = Level2BookBuilder<uint32_t, 1, 24, 4096>; // MIN_LEVELS = 24 -> TOP_CAPACITY = 32

// --- Level2BookBuilder (u64 price, QuoteData64) ---
[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l2_bid_insert(InspectL2Book &b, uint64_t price, uint32_t qty, uint32_t count) noexcept
{
    b.on_bid_insert(price, qty, count);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l2_bid_update(InspectL2Book &b, uint64_t price, uint32_t qty, uint32_t count) noexcept
{
    b.on_bid_update(price, qty, count);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l2_bid_delta(InspectL2Book &b, uint64_t price, int64_t qty_delta, int32_t count_delta) noexcept
{
    b.on_bid_delta(price, qty_delta, count_delta);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l2_bid_remove(InspectL2Book &b, uint64_t price) noexcept
{
    b.on_bid_remove(price);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l2_bid_insert_at(InspectL2Book &b, uint32_t idx, uint64_t price, uint32_t qty, uint32_t count) noexcept
{
    b.on_bid_insert_at(idx, price, qty, count);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l2_bid_update_at(InspectL2Book &b, uint32_t idx, uint64_t price, uint32_t qty, uint32_t count) noexcept
{
    b.on_bid_update_at(idx, price, qty, count);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l2_bid_remove_at(InspectL2Book &b, uint32_t idx, uint64_t price) noexcept
{
    b.on_bid_remove_at(idx, price);
}

// --- Level2BookBuilder (u32 price, QuoteData64) ---
[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l2_u32_bid_insert(InspectL2BookU32 &b, uint32_t price, uint32_t qty, uint32_t count) noexcept
{
    b.on_bid_insert(price, qty, count);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l2_u32_bid_update(InspectL2BookU32 &b, uint32_t price, uint32_t qty, uint32_t count) noexcept
{
    b.on_bid_update(price, qty, count);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l2_u32_bid_remove(InspectL2BookU32 &b, uint32_t price) noexcept
{
    b.on_bid_remove(price);
}

using InspectL3Book = Level3BookBuilder<
    uint64_t,
    1ULL,
    uint64_t,
    uint32_t,
    void,
    UINT64_MAX,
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
    16, 
    4096, 
    65536>;
// --- Level3BookBuilder (OrderMeta = void) ---
[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l3_bid_add(InspectL3Book &book, uint64_t id, uint64_t price, uint32_t qty) noexcept
{
    book.on_bid_add(id, price, qty);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l3_ask_cancel(InspectL3Book &book, uint64_t id, uint64_t price) noexcept
{
    book.on_ask_cancel(id, price);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l3_modify(InspectL3Book &book, uint64_t id, uint32_t new_qty) noexcept
{
    book.on_modify(id, [=](uint32_t &qty) noexcept { qty = new_qty; });
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l3_bid_replace(InspectL3Book &book, uint64_t id, uint64_t old_price, uint64_t new_price, uint32_t new_qty) noexcept
{
    book.on_bid_replace(id, old_price, new_price, new_qty);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
uint64_t inspect_l3_sweep_level(const InspectL3Book &book, const Level3Queue &q) noexcept
{
    uint64_t sum = 0;
    book.for_each_order(q, [&](uint64_t, uint32_t qty) noexcept { sum += qty; });
    return sum;
}

[[gnu::noinline, gnu::flatten, gnu::used]]
uint32_t inspect_l3_submit_bid(InspectL3Book &book, uint64_t limit_price, uint64_t id, uint32_t qty) noexcept
{
    uint32_t filled_qty = 0;
    return book.submit_bid(id, limit_price, qty, [&](uint64_t, uint64_t, uint32_t fill) noexcept { filled_qty += fill; });
}

[[gnu::noinline, gnu::flatten, gnu::used]]
uint32_t inspect_l3_submit_bid_prorata(InspectL3Book &book, uint64_t order_id, uint64_t limit_price, uint32_t qty, uint64_t &fill_sink) noexcept
{
    return book.submit_bid_prorata(order_id, limit_price, qty, [&](uint64_t p, uint64_t id, uint32_t q) noexcept
    {
        fill_sink += p + id + q;
    });
}

// --- Level3BookBuilder (OrderMeta = InspectOrderMeta, 8B) ---
[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l3_meta_bid_add(InspectL3MetaBook &book, uint64_t id, uint64_t price, uint32_t qty, InspectOrderMeta meta) noexcept
{
    book.on_bid_add(id, price, qty, meta);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l3_meta_ask_cancel(InspectL3MetaBook &book, uint64_t id, uint64_t price) noexcept
{
    book.on_ask_cancel(id, price);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
void inspect_l3_meta_modify(InspectL3MetaBook &book, uint64_t id, uint32_t new_qty, uint32_t new_flags) noexcept
{
    book.on_modify(id, [=](uint32_t &qty, InspectOrderMeta &meta) noexcept
    {
        qty        = new_qty;
        meta.flags = new_flags;
    });
}

[[gnu::noinline, gnu::flatten, gnu::used]]
uint64_t inspect_l3_meta_sweep_level(const InspectL3MetaBook &book, const Level3Queue &q) noexcept
{
    uint64_t sum = 0;
    book.for_each_order(q, [&](uint64_t, uint32_t qty, const InspectOrderMeta &meta) noexcept
    {
        sum += qty + meta.flags;
    });
    return sum;
}

[[gnu::noinline, gnu::flatten, gnu::used]]
uint32_t inspect_l3_meta_submit_bid(InspectL3MetaBook &book, uint64_t limit_price, uint64_t id, uint32_t qty, InspectOrderMeta meta) noexcept
{
    uint32_t filled_qty = 0;
    uint32_t rem = book.submit_bid(id, limit_price, qty, [&](uint64_t, uint64_t, uint32_t fill, const InspectOrderMeta &m) noexcept
    {
        filled_qty += fill + m.flags;
    }, meta);
    return rem + filled_qty;
}

[[gnu::noinline, gnu::flatten]] void inspect_l3_meta_bid_replace(
    InspectL3MetaBook &b, uint64_t order_id, uint64_t old_price, uint64_t new_price, uint32_t new_qty, InspectOrderMeta meta)
{
    b.on_bid_replace(order_id, old_price, new_price, new_qty, meta);
}

[[gnu::noinline, gnu::flatten, gnu::used]]
uint32_t inspect_l3_meta_submit_bid_prorata(
    InspectL3MetaBook &book, uint64_t order_id, uint64_t limit_price, uint32_t qty, InspectOrderMeta meta, uint64_t &fill_sink) noexcept
{
    return book.submit_bid_prorata(order_id, limit_price, qty, [&](uint64_t p, uint64_t id, uint32_t q, const InspectOrderMeta &m) noexcept
    {
        fill_sink += p + id + q + m.trader_id;
    }, meta);
}



using InspectCompositeMixed3 = CompositeBook<8, 4096, std::less<>,
    VenueSpec<uint32_t, 100>,
    VenueSpec<uint32_t, 10'000>,
    VenueSpec<uint64_t, 10'000'000ULL>>;

using InspectComposite8 = CompositeBook<8, 4096, std::less<>,
    VenueSpec<uint64_t, 100ULL>, VenueSpec<uint64_t, 100ULL>, VenueSpec<uint64_t, 100ULL>, VenueSpec<uint64_t, 100ULL>,
    VenueSpec<uint64_t, 100ULL>, VenueSpec<uint64_t, 100ULL>, VenueSpec<uint64_t, 100ULL>, VenueSpec<uint64_t, 100ULL>>;

using InspectComposite10 = CompositeBook<8, 4096, std::less<>,
    VenueSpec<uint32_t, 100>, VenueSpec<uint64_t, 100ULL>, VenueSpec<uint32_t, 100>, VenueSpec<uint64_t, 100ULL>, VenueSpec<uint32_t, 100>,
    VenueSpec<uint64_t, 100ULL>, VenueSpec<uint32_t, 100>, VenueSpec<uint64_t, 100ULL>, VenueSpec<uint32_t, 100>, VenueSpec<uint64_t, 100ULL>>;

using Book3U32Same = CompositeBook<8, 4096, std::less<>,
    VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>>;

using Book3U32Diff = CompositeBook<8, 4096, std::less<>,
    VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 1000>, VenueSpec<uint32_t, 10000>>;

using Book8U32Same = CompositeBook<8, 4096, std::less<>,
    VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>,
    VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>>;

using Book8MixedDiff = CompositeBook<8, 4096, std::less<>,
    VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 1000>, VenueSpec<uint32_t, 100>, VenueSpec<uint64_t, 10000>,
    VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 1000>, VenueSpec<uint32_t, 100>, VenueSpec<uint64_t, 10000>>;

using Book10U32Same = CompositeBook<8, 4096, std::less<>,
    VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>,
    VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>, VenueSpec<uint32_t, 100>>;

using Book10U64Same = CompositeBook<8, 4096, std::less<>,
    VenueSpec<uint64_t, 100>, VenueSpec<uint64_t, 100>, VenueSpec<uint64_t, 100>, VenueSpec<uint64_t, 100>, VenueSpec<uint64_t, 100>,
    VenueSpec<uint64_t, 100>, VenueSpec<uint64_t, 100>, VenueSpec<uint64_t, 100>, VenueSpec<uint64_t, 100>, VenueSpec<uint64_t, 100>>;


[[gnu::noinline, gnu::flatten]] void inspect_composite_merge_mixed3(InspectCompositeMixed3 &cb) { cb.merge_top(); }
[[gnu::noinline, gnu::flatten]] void inspect_composite_merge_8(InspectComposite8 &cb) { cb.merge_top(); }
[[gnu::noinline, gnu::flatten]] void inspect_composite_merge_10(InspectComposite10 &cb) { cb.merge_top(); }
[[gnu::noinline, gnu::flatten]] void inspect_composite_merge_3_u32_same(Book3U32Same &b) { b.merge_top(); }
[[gnu::noinline, gnu::flatten]] void inspect_composite_merge_3_u32_diff(Book3U32Diff &b) { b.merge_top(); }
[[gnu::noinline, gnu::flatten]] void inspect_composite_merge_8_u32_same(Book8U32Same &b) { b.merge_top(); }
[[gnu::noinline, gnu::flatten]] void inspect_composite_merge_8_mixed_diff(Book8MixedDiff &b) { b.merge_top(); }
[[gnu::noinline, gnu::flatten]] void inspect_composite_merge_10_u32_same(Book10U32Same &b) { b.merge_top(); }
[[gnu::noinline, gnu::flatten]] void inspect_composite_merge_10_u64_same(Book10U64Same &b) { b.merge_top(); }

[[gnu::noinline, gnu::flatten]] void inspect_composite_insert_3_u32_same(Book3U32Same &b, uint32_t price, uint32_t qty)
{
    b.insert<0>(price, qty);
}

[[gnu::noinline, gnu::flatten]] void inspect_composite_insert_8_u32_same(Book8U32Same &b, uint32_t price, uint32_t qty)
{
    b.insert<0>(price, qty);
}

[[gnu::noinline, gnu::flatten]] void inspect_composite_insert_8_mixed_diff(Book8MixedDiff &b, uint32_t price, uint32_t qty)
{
    b.insert<0>(price, qty);
}

[[gnu::noinline, gnu::flatten]] void inspect_composite_update_3_u32_same(Book3U32Same &b, uint32_t price, uint32_t qty)
{
    b.update<0>(price, [=](uint32_t &q) { q = qty; });
}

[[gnu::noinline, gnu::flatten]] void inspect_composite_update_8_u32_same(Book8U32Same &b, uint32_t price, uint32_t qty)
{
    b.update<0>(price, [=](uint32_t &q) { q = qty; });
}

[[gnu::noinline, gnu::flatten]] void inspect_composite_update_8_mixed_diff(Book8MixedDiff &b, uint32_t price, uint32_t qty)
{
    b.update<0>(price, [=](uint32_t &q) { q = qty; });
}

[[gnu::noinline, gnu::flatten]] void inspect_composite_remove_3_u32_same(Book3U32Same &b, uint32_t price)
{
    b.remove<0>(price);
}

[[gnu::noinline, gnu::flatten]] void inspect_composite_remove_8_u32_same(Book8U32Same &b, uint32_t price)
{
    b.remove<0>(price);
}

[[gnu::noinline, gnu::flatten]] void inspect_composite_remove_8_mixed_diff(Book8MixedDiff &b, uint32_t price)
{
    b.remove<0>(price);
}
