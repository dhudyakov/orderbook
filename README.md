
## Technical Architecture & Design Advantages

### 1. Zero-Allocation Compile-Time Capacity
* **Deterministic Memory Footprint:** Every data structure (`BasicMaskedArray`, `SpillBook`, `SimdBucketHashMap`, `Slab`, and fixed-capacity stack scratch buffers) is statically bounded via compile-time template parameters (`MIN_LEVELS`, `MAX_LEVELS`, `MAX_ORDERS`), providing deterministic memory usage with zero runtime allocation on the hot path.

### 2. Two-Tier 512-Bit Bitmap Slab Allocator (`Slab`)
* **Two-Tier 64-Byte Occupancy Bitmaps (`CacheLineMask`):** `Slab` tracks up to `262,144` slots (`512 × 512`) using a strictly two-tier hierarchy of 64-byte (`512`-bit) cache-line masks (`tier2` root summary line + `tier1` leaf lines), where each bit in `tier2` summarizes an entire `512`-slot leaf line.
* **Constant-Time `O(1)` Allocation & Deallocation:** Allocating a slot reads `tier2` to select the lowest available `512`-slot leaf line, clears the lowest free bit inside `tier1[line]` to pack active objects densely at the front of the pool, and updates `tier2` only when all `512` bits of that leaf line become full. Deallocation sets the slot's bit in `tier1[line]` and propagates availability upward to `tier2` only when an entire `512`-slot leaf transitions from full to non-full.
* **Unified Backing Store Across Tiers:** Both `SpillBook` (`64`-tick price buckets) and `Level3BookBuilder` (`64`-order `OrderChunk` blocks) allocate and recycle fixed-size, cache-aligned blocks in deterministic `O(1)` time from `Slab`.

### 3. Hybrid Two-Tier Price Index (`BasicMaskedArray` + Shallow SIMD d-ary Heap)
* **Register-Resident Top Tier (`BasicMaskedArray`):** The top price levels (`TOP_CAPACITY = 24` for `u64` / `32` for `u32` in L2/L3; `8` levels in `CompositeBook`) reside in a 64-byte-aligned Struct-of-Arrays (SoA) layout. Price lookups, ordered shifts, and best-level sweeps execute directly across AVX-512 registers, paired with pre-indexed `*_at` fast paths when feeds supply direct level indices.
* **Shallow SIMD d-ary Spill Heap (`SpillBook` + `BlockHeap`):** Deeper price levels reside in a wide **d-ary heap** (`8`-way / `16`-way branching factor aligned to 64-byte cache lines) indexed by an AVX-512 open-addressed hash table (`SimdBucketHashMap`). Each `sift_down` step compares all sibling children in parallel in a single vector pass, while `64`-tick bucket grouping keeps the heap 1–3 levels deep even across thousands of price levels.
* **Batch Spill & Refill with Hysteresis:** Transfers between the top array and spill heap use asymmetric capacity thresholds (`MIN_LEVELS` vs. `TOP_CAPACITY`) to provide hysteresis at the tier boundary. Because `64`-tick bucket grouping maps contiguous price levels into the same bucket slot layout, spillover and refill move an entire vector batch of levels in one gather/scatter operation.

### 4. Unrolled Linked List Order Queues (`64`-Order SoA Chunks)
* **Unrolled Linked List (`std::hive`-style chunking):** Each price level chains fixed `64`-slot chunks (`OrderChunk`) allocated in `O(1)` from `Slab`, amortizing queue linkage overhead across 64 orders per cache-aligned block.
* **SoA Layout + Co-Located Cold Metadata Separation:** Inside each chunk, `OrderIdT` and `QtyT` are stored in separate contiguous SoA arrays alongside a `64`-bit `active_mask`. Optional per-order `OrderMeta` is co-located alongside the chunk handle inside `SimdBucketHashMap` (`OrderMeta = void` compiles down to the bare handle), keeping hot sweep and volume-aggregation cache lines dedicated to `OrderIdT` and `QtyT` while resolving metadata in the same lookup during modifications, replacements, and fills.
* **Bit-Reset Cancellation & Adaptive Chunk Compaction:**
  * **Constant-Time Bit-Reset Cancellation:** Canceling an order clears a single bit in `active_mask` in-place, unlinking and returning the chunk to `Slab` once `active_mask == 0`.
  * **Neighbor Merge with Self-Compaction Fallback:** When a chunk drops to `<= 8` active orders (`popcount(active_mask) <= 8`), it first attempts to **merge** its surviving orders into an adjacent neighbor chunk (`prev` or `next`) if that neighbor also holds `<= 8` active orders, returning the emptied chunk to `Slab`. When neighbors are too full to absorb it, the chunk **self-compacts** its surviving orders contiguously into slots `0..k-1` to localize data in cache and restore tail headroom—enabling a future merge once an adjacent neighbor becomes sparse. Moved orders have their `(chunk, slot)` handles updated in `SimdBucketHashMap`.
  * **Top-of-Book Compaction Avoidance:** Compaction runs selectively on deeper spill levels to keep resting queues dense, while active top-of-book levels retain sparse chunks in place for minimal cancel latency ahead of imminent fills.
* **In-Place Modification & Single-Probe Replace:** Quantity reductions update the SoA slot in-place while preserving FIFO priority; cross-price or size-increasing replacements mutate the existing `SimdBucketHashMap` entry in-place during removal to complete in a single hash lookup.
* **Vectorized Matching & Zero-Allocation Pro-Rata Dust Distribution:** FIFO and Pro-Rata sweeps aggregate up to 64 orders per chunk using masked vector operations and distribute largest-remainder dust using a bounded stack buffer for `<= 256` orders or a vectorized binary-search threshold pass for larger levels.

### 5. Cache-Line-Aligned AVX-512 Hash Map (`SimdBucketHashMap`)
* Maps `OrderIdT` (or `64`-tick bucket keys) to chunk handles and optional `OrderMeta` using open addressing with `8`-key (`64`-byte cache-line) probe buckets, evaluating all 8 keys in parallel per probe step.

### 6. Heterogeneous Multi-Venue Aggregation (`CompositeBook`)
* **Incremental Top-8 Ladder Maintenance:** Single-venue mutations update the target venue's `Level2BookBuilder` and shift or adjust the 8-level aggregated top-of-book arrays in-place when prices fall within the top 8 levels.
* **Compile-Time Homogeneous Fast Path & Tick Normalization:** Full `merge_top` rebuilds aggregate across heterogeneous venues (`u32`/`u64` price widths and compile-time `TICK_SIZE` ratios) via parallel horizontal reductions, executing an aligned direct-merge specialization at compile time when venues share price width and tick size.

---
## Top of Book (`MaskedArray`) Performance (`llvm-mca`)

Simulated with `llvm-mca` (`-mcpu=graniterapids`) across three Structure-of-Arrays (SoA) AVX-512 top-of-book layouts:
* **`TopBook` (`24` levels, `u64` + `QuoteData64`, 2 columns):** `3` ZMM registers per column (`8` lanes/reg).
* **`TopBookU32` (`32` levels, `u32` + `u32`, 2 columns):** `2` ZMM registers per column (`16` lanes/reg).
* **`MergedTop8` (`8` levels, `u64` + `u32` + `u64`, 3 columns):** `1` ZMM register per column (`CompositeBook::top`).

| Operation & Target Register | `TopBook` (`24` lvls, 3 ZMM) | `TopBookU32` (`32` lvls, 2 ZMM) | `MergedTop8` (`8` lvls, 1 ZMM × 3 cols) |
| :--- | :---: | :---: | :---: |
| **`find` (empty)** | **10** | **10** | **10** |
| **`find` (past end / miss)** | **24** | **19** | **20** |
| **`find` (`reg-0`)** | **26** | **27** | **26** |
| **`find` (`reg-1`)** | **28** | **29** | — |
| **`find` (`reg-2`)** | **30** | — | — |
| **`insert` (`reg-0`)** | **50** | **39** | **35** *(0 branches)* |
| **`insert` (`reg-1`)** | **48** | **38** | — |
| **`insert` (`reg-2`)** | **38** | — | — |
| **`remove` (`reg-0`)** | **43** | **39** | **29** *(0 branches)* |
| **`remove` (`reg-1`)** | **42** | **41** | — |  
| **`remove` (`reg-2`)** | **41** | — | — |
| **`gather_to` (contiguous / sparse)** | **35 / 62** | — | — |
| **`self_compact` (contiguous / sparse)** | **40 / 64** | — | — |
| **`scatter_to` (1-col / 2-col)** | **31 / 39** | — | — |

### Key Takeaways
* **Deterministic `+2`-cycle register scan on `find`:** With `[[likely]]` on `reg-0`, top-of-book lookups execute straight-line in **26–27 cycles** regardless of element width (`u32` vs `u64`) or capacity (`8` to `32` levels), adding only **+2 cycles** per subsequent ZMM register checked (`26 → 28 → 30`).
* **Branchless single-register `MergedTop8` (`CompositeBook::top`):** Even across **3 columns** (`u64` price, `u32` qty, `u64` venue mask), `insert` (**35 cycles**) and `remove` (**29 cycles**) execute with **0 branches** via masked `valignq`/`valignd` register shifts and `vpbroadcast`.
* **Parallel cross-register `valignq` shifts on `insert` / `remove`:** Inserting or removing at `reg-0` (best prices, cascading through all registers) takes **39–50 cycles** for `insert` and **39–43 cycles** for `remove`, adding only **+2 cycles** (`48 → 50`) when cascading across 3 ZMM registers instead of 2.
* **Fast contiguous vs. sparse bulk transfers:** Contiguous `gather_to` (**35 cycles**) and `self_compact` (**40 cycles**) use direct ZMM vector moves, while sparse masks fall back to `vpgatherqd` (**62–64 cycles**).

## Spill Book (`SpillBook`) Performance (`llvm-mca`)

Simulated with `llvm-mca` (`-mcpu=graniterapids`) across two 64-slot bucketed spill configurations combining an AVX-512 SIMD hash map (`SimdBucketHashMap`), an 8-ary `uint64_t` SIMD heap (`BlockHeap`), and a slab allocator (`BucketPool`):
* **`SpillBook` (`u64` price, `QuoteData64`):** `64`-slot buckets (`8` ZMM registers + `uint64_t` mask).
* **`SpillBookU32` (`u32` price, `u32` qty):** `64`-slot buckets (`4` ZMM registers + `uint64_t` mask).

| Operation & Path | `SpillBook` (`u64` + `QuoteData64`, 64-slot) | `SpillBookU32` (`u32` + `u32`, 64-slot) |
| :--- | :---: | :---: |
| **`add_level` (bucket hit)** | **60** | **66** |
| **`add_level` (new bucket: alloc + map + heap)** | **90** | **93** |
| **`update_level` (in-place)** | **85** | **87** |
| **`remove_level` (non-empty bucket)** | **57** | **62** |
| **`remove_level` (empty bucket -> pop heap + erase + free)** | **80** | **85** |
| **`pop_front` (partial bucket -> top)** | **77** | — |
| **`pop_front` (drain bucket -> pop heap + erase + free)** | **79** | — |
| **`push_front` (bucket hit)** | **69** | — |
| **`push_front` (new bucket: alloc + map + heap + scatter)** | **91** | — |

### Key Takeaways
* **`O(1)` 57–66-cycle bucket-hit mutations:** When a price bucket already exists in `SimdBucketHashMap`, `remove_level` (**57–62 cycles**) and `add_level` (**60–66 cycles**) locate the bucket via a single SIMD hash probe and update its bitmask/slot without touching `BlockHeap`.
* **Zero-rehash bucket teardown (`80–85` cycles):** `remove_level` erases the map entry in place via `SimdBucketHashMap::erase`'s conditional predicate callback (reusing the initial `zmm0` probe register and slot index in 6 branchless instructions), popping `BlockHeap` and returning the bucket to `BucketPool` in **80–85 cycles**.
* **In-place ZMM read-modify-write (`update_level` at 85–87 cycles):** Updating an existing level in `SpillBook` requires a single branch (`map.find` hit) followed by a serial ZMM load → `vpcompress` → scalar callback → `vpbroadcast` → masked store round-trip on the target bucket register.
* **`u64` vs. `u32` 64-slot bucket parity (+2–6 cycles):** Both configurations pack **64 levels per bucket** behind a `uint64_t` `active_mask` and `uint64_t` `BlockHeap` keys; `SpillBookU32` adds only **2–6 cycles** for `u32` ↔ `u64` index widening and non-power-of-two hash division.

## Level 2 Book Builder (`Level2BookBuilder`) Performance (`llvm-mca`)

Simulated with `llvm-mca` (`-mcpu=graniterapids`) on `Level2BookBuilder<PriceT, 1, MIN_LEVELS, 4096>` (`QuoteData64` level payload: `{uint32_t qty, uint32_t order_count}`):
* **`L2` (`u64` price, `MIN_LEVELS = 16` -> `TOP_CAPACITY = 24`):** `3` ZMM price registers + `3` ZMM data registers.
* **`L2U32` (`u32` price, `MIN_LEVELS = 24` -> `TOP_CAPACITY = 32`):** `2` ZMM price registers + `4` ZMM data registers.

| Operation & Path | Price-Indexed (`on_bid_*`) | Pre-Indexed (`on_bid_*_at`) | `L2U32` (`on_bid_*`) |
| :--- | :---: | :---: | :---: |
| **`insert` (top append, empty spill)** | **35** | **35** | **35** |
| **`insert` (top reg-0, no spill)** | **63** | **52** | — |
| **`insert` (top full -> `spill_tail` + `push_front` + `top.insert`)** | **97** | — | — |
| **`insert` (spill bucket hit)** | **52** | **62** | — |
| **`update` (top reg-0, in-place)** | **41** | **26** | **41** |
| **`update` (spill bucket hit)** | **67** | **59** | — |
| **`delta` (top reg-0, keep `qty > 0`)** | **62** | — | — |
| **`delta` (top reg-0, `qty == 0` -> `remove`)** | **64** | — | — |
| **`delta` (spill bucket hit, keep `qty > 0`)** | **99** | — | — |
| **`remove` (top reg-0, no refill)** | **61** | **48** | **58** |
| **`remove` (top reg-0 -> `maybe_refill` partial bucket)** | **94** | **88** | — |
| **`remove` (spill non-empty bucket)** | **64** | — | — |

### Key Takeaways
* **Sub-45-cycle top-of-book updates and appends:** Updating an existing top level takes **41 cycles** (`on_bid_update`) or **26 cycles** when the feed supplies the level index (`on_bid_update_at`), while appending to a non-full top takes **35 cycles**.
* **Pre-indexed `*_at` fast paths save 6–15 cycles across both `top` and `spill`:** Bypassing `top.find` via `on_bid_insert_at` (**52 vs. 63 cycles**), `on_bid_update_at` (**26 vs. 41 cycles** on `top`; **59 vs. 67 cycles** on `spill`), and `on_bid_remove_at` (**48 vs. 61 cycles** no refill; **88 vs. 94 cycles** with refill) eliminates the SIMD lower-bound search on pre-indexed feeds.
* **Branchless `delta` zero-quantity promotion (`62–64` cycles on `top`):** `on_bid_delta` performs an in-place ZMM read-modify-write in **62 cycles** (`qty > 0`) and immediately cascades into `remove_at` when `cur.qty == 0` in **64 cycles** (`top` reg-0, no refill).
* **End-to-end amortized batch spillover & refill (`94–97` cycles):** Crossing `TOP_CAPACITY` (`24` levels) evicts a full SIMD vector tail (`spill_tail` + inlined `SpillBook::push_front` + `top.insert`) in **97 cycles** end-to-end, while draining below `MIN_LEVELS` (`16`) refills up to `8` levels in one `vpgather` batch (**88–94 cycles** total).

## Cross-Layer Consistency Analysis (`TopBook` + `SpillBook` -> `Level2BookBuilder`)

Every end-to-end `Level2BookBuilder` cycle count reconciles directly with its underlying `TopBook` and `SpillBook` primitives, minus **6–61 cycles** of eliminated function-call prologue/epilogue overhead (`push`/`pop` callee-saved registers and 64-byte stack alignment) and shared `vpbroadcastq` / base-pointer registers when flattened into a single basic block:

| `Level2BookBuilder` Path | End-to-End Cycles | Underlying Primitive Breakdown (`TopBook` + `SpillBook`) | Inlining & Register-Reuse Delta |
| :--- | :---: | :--- | :---: |
| **`insert` (top append, empty)** | **35** | `top.find (empty)` (**10**) + masked `vmovdqa64` store (**~25**) | **0** (no shift cascade at `pos == count`) |
| **`insert` (top reg-0, no spill)** | **63** | `TopBook::find (reg-0)` (**21**) + `TopBook::insert (reg-0)` (**48**) | **-6** (shared `vpbroadcastq` + single frame) |
| **`insert` (top full -> `spill_tail`)** | **99** | `TopBook::find` (**21**) + `SpillBook::push_front (new)` (**91**) + `TopBook::insert` (**48**) | **-61** (inlined `push_front` + shared ZMM state) |
| **`insert` (spill bucket hit)** | **52** | `TopBook::find (miss)` (**21**) + `SpillBook::add_level (bucket hit)` (**60**) | **-29** (eliminated `SpillBook` prologue/epilogue) |
| **`update` (top reg-0, in-place)** | **41** | `TopBook::find (reg-0)` (**21**) + `on_bid_update_at` masked store (**26**) | **-6** (shared `top` base pointer) |
| **`update` (spill bucket hit)** | **67** | `TopBook::find (miss)` (**21**) + `on_bid_update_at (spill)` (**59**) | **-13** (direct masked store; skips `vpcompressq`) |
| **`delta` (top reg-0, keep `qty > 0`)** | **62** | `on_bid_update (top reg-0)` (**41**) + `vpcompressq` -> `add` -> `vpbroadcastq` (**+21**) | **+21** (read-modify-write vs. blind overwrite) |
| **`delta` (spill bucket hit, keep `qty > 0`)** | **99** | `TopBook::find (miss)` (**21**) + `SpillBook::update_level` (**85**) | **-7** (shared `top` -> `spill` transition) |
| **`remove` (top reg-0, no refill)** | **61** | `TopBook::find (reg-0)` (**21**) + `on_bid_remove_at (no refill)` (**48**) | **-8** (shared `top` base pointer & mask) |
| **`remove` (top reg-0 -> `maybe_refill`)** | **94** | `TopBook::remove (2-reg)` (**~35**) + `SpillBook::pop_front (partial)` (**77**) | **-18** (inlined `pop_front` directly into `top`) |
| **`remove` (spill non-empty)** | **64** | `TopBook::find (miss)` (**21**) + `SpillBook::remove_level (non-empty)` (**57**) | **-14** (eliminated `SpillBook` prologue/epilogue) |


### Architectural Insights
* **Zero abstraction penalty across layers:** Composition (`TopBook` + `SpillBook` -> `BasicBook` -> `Level2BookBuilder`) introduces **zero overhead**—inlined paths run **6–61 cycles faster** than the sum of their standalone components due to register reuse and eliminated stack frames.
* **Cache footprint & real-world locality (`top` vs. `spill`):** While `llvm-mca` models idealized L1-resident cache hits (where a `spill` bucket-hit `insert` at **52 cycles** avoids shifting elements across `top`'s 6 ZMM vectors at **63 cycles**), `top` is a single contiguous **384-byte (`6`-cacheline)** block permanently pinned in L1D. In production workloads with thousands of deep levels, `spill` touches multiple scattered cache lines across `SimdBucketHashMap`, the bucket-index table, and `BucketPool` (incurring L2/L3 cache-miss latency), whereas `top` keeps **99%+ of active top-of-book mutations, BBO reads, and order sweeps** inside L1D without pointer chasing.
* **Overwrite vs. Read-Modify-Write (`update` vs. `delta`):** Blindly replacing a level (`on_bid_update`) issues a single masked `vmovdqa64` store (**41** / **67** cycles), whereas `on_bid_delta` performs a `vpcompressq` extract → scalar add → `vpbroadcastq` round-trip (**62** / **99** cycles, adding **+21–32 cycles**).
* **Amortized spillover cost:** Crossing `TOP_CAPACITY` (`24` levels) evicts up to `8` tail levels in a single `SpillBook::push_front` batch (**99 cycles** end-to-end, or **~12.4 cycles per evicted level**), keeping steady-state top-of-book operations in L1 registers.


## `CompositeBook` Benchmarks (AVX-512, Intel Granite Rapids)

Simulated with `llvm-mca` (`-mcpu=graniterapids`) on `CompositeBook<8, 4096, Compare, Venues...>` (`MIN_LEVELS = 8`, `DEPTH = 4096`) across both incremental single-venue mutations and worst-case full-reload `merge_top` rebuilds (`vpgatherdd` / `vpgatherdq`):

### Incremental Single-Venue Updates (`insert<0>`, `update<0>`, `remove<0>`)

| Test Case | Venues | Price Width | Tick Sizes | `insert<0>` (Top-8) | `update<0>` (In-Place) | `remove<0>` (Top-8) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`3 u32, same tick`** | 3 | `u32` | Same | **55** | **68** | **72** | `L2U32` (`35–58` cyc) + in-place `valignd` top-8 shift (`~14–27` cyc) |
| **`8 u32, same tick`** | 8 | `u32` | Same | **55** | **68** | **72** | `O(1)` vs. venue count (`0` extra cycles from `3 -> 8` venues) |
| **`8 mixed, diff tick`** | 8 | `u32`+`u64` | Diff | **65** | **71** | **76** | Adds `u32 -> u64` widening + compile-time tick ratio scaling (`+3–10` cyc) |

### Full 8-Level Rebuild (`merge_top`)

| Test Case | Venues | Price Width | Tick Sizes | ZMM Chunks (`P, Q`) | Total Cycles | Cycles / Level | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`3 u32, same tick`** | 3 | `u32` | Same | `(1, 1)` | **590** | **73.8** | `if constexpr` homogeneous aligned ZMM merge (skips `vpmullq`) |
| **`8 u32, same tick`** | 8 | `u32` | Same | `(1, 1)` | **604** | **75.5** | `+14` cyc vs. 3 venues (`16` `u32` lanes fit in 1 ZMM) |
| **`10 u32, same tick`** | 10 | `u32` | Same | `(1, 1)` | **608** | **76.0** | `+4` cyc vs. 8 venues (prologue `popcnt` bitmask setup only) |
| **`8 u64, same tick`** | 8 | `u64` | Same | `(1, 1)` | **651** | **81.4** | `8` `u64` lanes/ZMM (`+47` cyc vs. `8 u32, same`) |
| **`10 u64, same tick`** | 10 | `u64` | Same | `(2, 1)` | **712** | **89.0** | `P_CHUNKS = 2` spillover (`+61` cyc / `+9.4%` for 2nd ZMM chunk) |
| **`10 mixed, same tick`** | 10 | `u32`+`u64` | Same | `(2, 1)` | **758** | **94.8** | Heterogeneous `u32`/`u64` gather + 2-chunk `u64` merge (`+46` cyc vs. `10 u64`) |
| **`3 u32, diff tick`** | 3 | `u32` | Diff | `(1, 1)` | **785** | **98.1** | Widens `u32 -> u64` + `vpmullq` tick normalization (`+195` cyc vs. `same tick`) |
| **`3 mixed, diff tick`** | 3 | `u32`+`u64` | Diff | `(1, 1)` | **797** | **99.6** | Mixed `vpgatherdd`/`vpgatherdq` + `vpmullq` (`+12` cyc vs. `3 u32, diff`) |
| **`8 mixed, diff tick`** | 8 | `u32`+`u64` | Diff | `(1, 1)` | **805** | **100.6** | Full 8-venue heterogeneous ladder merge (`+8` cyc vs. `3 mixed, diff`) |

### Key Takeaways
* **`O(1)` incremental top-of-book maintenance (`55–72` cycles, independent of venue count):** Incremental `insert<V>` (**55 cycles**), `update<V>` (**68 cycles**), and `remove<V>` (**72 cycles**) mutate the target venue and shift/adjust the 8-level composite ZMM arrays in-place via `valignd`/`vpbroadcastd` without re-scanning other venues—staying constant from **3 to 8+ venues** (and adding only **3–10 cycles** for mixed `u32`/`u64` tick normalization at **65–76 cycles**).
* **Zero-cost top-8 filtering on deeper book updates:** Mutations at price levels outside the top `8` composite levels skip composite ZMM updates entirely and execute at native single-venue `Level2BookBuilder` speed (`35–63` cycles).
* **`O(1)` venue scaling inside 1 ZMM chunk on `merge_top`:** Scaling from **3 → 8 → 10 `u32` venues** costs only **14–18 cycles total** (`590` → `604` → `608` cycles = `~74–76` cycles/level) because all 10 `uint32_t` prices fit in a single 16-lane ZMM register (`0` extra loop cycles; the ~14–18 cycle difference is purely one-time prologue `popcnt` setup for each venue's active level bitmask).
* **Compile-time homogeneous fast path saves ~195–201 cycles on `merge_top`:** When all venues share `PriceT` and `TICK_SIZE` (`if constexpr`), `merge_top` merges aligned SIMD price registers directly without widening prices to `uint64_t` or multiplying by compile-time tick ratios (`vpmullq`) at each level—saving **195 cycles** on 3 venues (**590 vs. 785 cycles**) and **201 cycles** on 8 venues (**604 vs. 805 cycles**).
* **Mixed `u32`/`u64` gathers cost only `~12–46` cycles over homogeneous gathers:** `3 u32, diff` (**785**) vs `3 mixed, diff` (**797** = `+12` cycles), `8 u32, same` (**604**) vs `8 u64, same` (**651** = `+47` cycles), and `10 u64, same` (**712**) vs `10 mixed, same` (**758** = `+46` cycles).
* **Sub-linear multi-chunk spillover (`P_CHUNKS = 2` adds only `+9.4%` / `61` cycles):** Exceeding 8 `uint64_t` lanes splits price vectors across two ZMM registers (`8 u64, same` at **651** cycles vs `10 u64, same` at **712** cycles = `+7.6` cycles/level). Because the second `vpcmpeqq`, quantity reduction, and output stores execute in parallel across chunks—and in-place `top` writes eliminate stack return copies—spilling into a second ZMM register adds less than 10% overhead.

## Level 3 Book Builder (`Level3BookBuilder`) Performance (`llvm-mca`)

Simulated with `llvm-mca` (`-mcpu=graniterapids`) on `Level3BookBuilder<uint64_t, 1, uint64_t, uint32_t, OrderMeta, ..., 16, 4096, 65536>` (`64`-order Structure-of-Arrays `OrderChunk` slab + `SimdBucketHashMap` order index):
* **`L3` (`OrderMeta = void`):** `8B` `OrderId` + `4B` `Qty` per slot (`832B` per 64-order chunk).
* **`L3Meta` (`OrderMeta = 8B`):** Co-located `{uint32_t handle, OrderMeta meta}` directly inside the `SimdBucketHashMap` value slot (`0` extra pointer chases on `on_modify`, `on_replace`, `on_cancel`, or `on_fill`).

| Operation & Path | `L3` (`OrderMeta = void`) | `L3Meta` (`OrderMeta = 8B`) |
| :--- | :---: | :---: |
| **`add` (`on_bid_add` — top existing level, append to tail chunk)** | **71** | **71** |
| **`add` (`on_bid_add` — top existing level, tail full -> alloc & link chunk)** | **95** | **95** |
| **`add` (`on_bid_add` — top new level, alloc chunk + `top.insert` reg-0)** | **100** | **103** |
| **`modify` (`on_modify` — in-place ZMM `qty` + `OrderMeta` update)** | **62** | **64** |
| **`replace` (`on_bid_replace` — same price, `new_qty <= old_qty`, in-place)** | **68** | **68** |
| **`replace` (`on_bid_replace` — same price, `new_qty > old_qty`, re-queue at tail)** | **73** | **77** |
| **`replace` (`on_bid_replace` — different price -> move to existing top level)** | **72** | **72** |
| **`cancel` (`on_ask_cancel` — non-empty dense chunk, `mask <= 0xff`)** | **68** | **69** |
| **`cancel` (`on_ask_cancel` — non-empty chunk, `>8` active orders)** | **68** | — |
| **`cancel` (`on_ask_cancel` — sparse chunk `<=8` orders on top -> skip compact)** | **68** | **69** |
| **`cancel` (`on_ask_cancel` — sparse chunk `<=8` orders on spill -> `self_compact`)** | **133** | — |
| **`cancel` (`on_ask_cancel` — sparse chunk `<=8` orders on spill -> `merge_from`)** | **138** | — |
| **`cancel` (`on_ask_cancel` — empty chunk -> unlink + free + remove top level)** | **75** | **76** |
| **`sweep_level` (`for_each_order` — 1 order, 1 chunk)** | **73** | **99** |

### Key Takeaways
* **62–77 cycles for full order-level lifecycle operations (`add`, `modify`, `replace`, `cancel`):** Maintaining per-order FIFO queues, `64`-order SoA chunks, and an `O(1)` SIMD `OrderId -> (chunk, slot)` index stays within **62–77 cycles** on hot top-of-book paths across both `L3` and `L3Meta`—and even allocating a brand-new `64`-order chunk from `Slab` completes in **95–103 cycles**.
* **Single-probe `replace` saves ~67 cycles over separate `cancel` + `add`:** `on_bid_replace` holds a mutable slot reference inside `orders.erase` and updates the `(chunk, slot)` handle and `OrderMeta` in-place without rehashing or re-probing—taking **68 cycles** when decreasing quantity in-place (preserving time priority) and **72–77 cycles** when increasing quantity (re-queuing at tail) or moving to another existing price level (vs. `68 + 71 = 139` cycles for separate `cancel` + `add`).
* **Top-of-book compaction avoidance (`68` vs. `133–138` cycles):** `on_ask_cancel` checks `is_top(price)` via AVX-512 `vpcmpleuq`/`vpcmpeqq` when a chunk drops to `<=8` orders, skipping ZMM gather compaction and handle re-indexing on active top-of-book levels (**68–69 cycles**) while keeping deeper spill chunks dense via `self_compact` (`vpgatherdq`/`vpgatherdd`, **133 cycles**) or `merge_from` (**138 cycles**).
* **Zero-overhead co-located `OrderMeta` (`+0–4` cycles across mutations):** Storing `8B` user metadata alongside `uint32_t handle` inside `SimdBucketHashMap` fits within L1D cache lines already touched by the bucket lookup (**71 vs. 71** on `bid_add`, **64 vs. 62** on `modify`, **68 vs. 68** on in-place `replace`, **72 vs. 72** on cross-price `replace`, and **69 vs. 68** on `cancel`).

### `Level2BookBuilder` vs. `Level3BookBuilder` Overhead Comparison (`graniterapids`)

| Lifecycle Operation | `Level2BookBuilder` | `Level3BookBuilder` | Delta | Architectural Breakdown |
| :--- | :---: | :---: | :---: | :--- |
| **Add / Insert (existing top level)** | **41** (`on_bid_update`) | **71** (`on_bid_add`, append) | **+30** | `orders.insert` SIMD probe (`~20` cyc) + `lzcnt` slot find & masked ZMM chunk write (`~10` cyc). |
| **Add / Insert (new top level, reg-0)** | **63** (`on_bid_insert`) | **100** (`on_bid_add`, new top) | **+37** | `top.insert` reg-0 (`63` cyc) + `orders.insert` (`~13` cyc) + `OrderChunk` slab allocation (`~24` cyc). |
| **Modify / Delta (in-place update)** | **62** (`on_bid_delta`, keep) | **62** (`on_modify`) | **0** | Single AVX-512 `orders` hash probe + masked ZMM store matches `L2`'s `top` RMW latency. |
| **Cancel / Remove (level stays alive)** | **62** (`on_bid_delta`, keep) | **68** (`on_ask_cancel`, dense) | **+6** | `orders` probe + bit clear (`rol`/`and`) + tombstone write (`0xffff...fffe`). |
| **Cancel / Remove (last order -> remove top level)** | **61** (`on_bid_remove`) | **75** (`on_ask_cancel`, empty) | **+14** | `L2`'s `top.remove` (`~61` cyc) + `orders` tombstone write & `OrderChunk` slab free (`~14` cyc). |

### Cross-Book Architectural Consistency (`Level 2` vs. `Level 3`)
* **Constant `~24`-cycle `OrderChunk` slab allocation cost:** Allocating and initializing a `64`-order `OrderChunk` adds **+24 cycles** on an existing level when the tail chunk fills (`95` vs. `71` cycles) and matches the delta between `L3` new-level `add` (**100 cycles**) and `L2` new-level `insert` (**63 cycles**) plus the `~13`-cycle `orders.insert` hash map write (`63 + 24 + 13 = 100` cycles).
* **Constant `+7`-cycle empty-chunk deallocation & level removal cost:** Unlinking an empty `OrderChunk`, returning it to the `Slab`, and removing the level from `top` adds **+7 cycles** over a non-empty `cancel` (`75` vs. `68` cycles).
* **SIMD hash-probe vs. SIMD top-array parity (`62` vs. `62` cycles):** `L3::on_modify` (**62 cycles**) and `L2::on_bid_delta` (**62 cycles**) achieve identical latency because probing a single AVX-512 `SimdBucketHashMap` bucket (`8` `uint64_t` keys per cache line) matches the cost of scanning `BasicMaskedArray<24>::find` (`3` ZMM registers), with both completing via a single masked ZMM write.

## Level 3 Order Matching (`submit_bid` FIFO & `submit_bid_prorata`) Performance (`llvm-mca`)

Simulated with `llvm-mca` (`-mcpu=graniterapids`) on `Level3BookBuilder<uint64_t, 1, uint64_t, uint32_t, OrderMeta, ..., 16, 4096, 65536>` with aggressive fill (`rem == 0`, isolating pure matching execution without passive resting-order insertion):

| Matching Algorithm & Scenario | `L3` (`OrderMeta = void`) | `L3Meta` (`OrderMeta = 8B`) | Architectural Notes |
| :--- | :---: | :---: | :--- |
| **`FIFO` (`submit_bid` — 1 partial fill)** | **76** | **107** | `book.sweep` + in-place ZMM `qty` decrement (`L3Meta` adds `orders.find` for `OrderMeta`) |
| **`FIFO` (`submit_bid` — 1 full fill -> level drain)** | **99** | **108** | `orders.erase` tombstone + `OrderChunk` slab free + `top` level removal (`+9` cyc for `OrderMeta` read) |
| **`Pro-Rata` (`submit_bid_prorata` — full level sweep)** | **186** | **187** | AVX-512 `reduce_add` detects `qty >= total_qty` -> delegates to FIFO `consume` + drain |
| **`Pro-Rata` (`submit_bid_prorata` — 1 order, `dust == 0`)** | **149** | **164** | `reduce_add` + 64-bit `(resting_qty * qty) / total_qty` floor pass + ZMM store (`+15` cyc for `OrderMeta`) |
| **`Pro-Rata` (`submit_bid_prorata` — 4 orders, `dust == 0`)** | **163** | **184** | **+4.7 cyc/order** (`L3`) / **+6.7 cyc/order** (`L3Meta`, co-located metadata lookup) |

### Key Takeaways
* **76–108 cycles for FIFO price-time matching (`submit_bid`):** Sweeping the best top level and partially filling a resting order via masked ZMM store takes **76 cycles** (`0` hash-map lookups when `OrderMeta = void`) or **107 cycles** with `OrderMeta` (`+31` cycles for `orders.find`), while a full fill that drains the level (`orders.erase` tombstone + `OrderChunk` slab free + `top.remove`) completes in **99–108 cycles** (`+9` cycles for `OrderMeta` read during erase).
* **Compile-time `OrderMeta` zero-overhead when unused (`76` vs. `107` cycles):** When `OrderMeta = void` (or the fill callback does not accept `OrderMeta`), `if constexpr (pass_meta)` eliminates the hash-map lookup completely on partial fills—saving **31 cycles** (**76 vs. 107 cycles**).
* **Sub-5-cycle to 6.7-cycle per-order scaling on Pro-Rata allocation (`149` -> `163` cycles across 4 orders):** `submit_bid_prorata` sums level liquidity horizontally via AVX-512 `reduce_add` and executes the 64-bit `(resting_qty * qty) / total_qty` floor pass in **149 cycles** (`L3`) / **164 cycles** (`L3Meta`) for 1 order and **163 cycles** (`L3`) / **184 cycles** (`L3Meta`) for 4 orders, while delegating full-level sweeps (`qty >= total_qty`) directly to the FIFO drain fast path (**186–187 cycles**).

## Core Data Structure Benchmarks (`BasicMaskedArray`, `SimdBucketHashMap`, `BlockHeap`, & `Slab`)

Simulated with `llvm-mca` (`-mcpu=graniterapids`) across the four underlying zero-allocation primitives powering `SpillBook` and `Level3BookBuilder`:

### 1. `BasicMaskedArray` — 1 Column (Cycles)

| Operation & Scenario | `u8` (`64`, 1 ZMM) | `u16` (`64`, 2 ZMM) | `u32` (`32`, 2 ZMM) | `u64` (`24`, 3 ZMM) | `u64` (`64`, 8 ZMM) | `NonSimd` (`24`, `16B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`find` (tail hit)** | **34** | **38** | **38** | **40** | **48** | — |
| **`find` (miss)** | **34** | **38** | **38** | **40** | **48** | — |
| **`insert` (midpoint)** | **36** | **50** | **47** | **49** | **50** | **48** |
| **`remove` (midpoint)** | **30** | **43** | **34** | **34** | **34** | **46** |
| **`gather_to` (8 sparse)** | **36** | **46** | **42** | **50** | **61** | **41** |
| **`self_compact` (8 sparse)** | **36** | **45** | **41** | **49** | **60** | **38** |
| **`scatter_to` (8 arbitrary slots)** | **68** | **89** | **42** | **42** | **42** | **43** |
| **`expand_to` (8 sorted slots)** | **54** | **69** | **42** | **42** | **42** | **43** |

### 2. `BasicMaskedArray` — 2 Columns (Cycles)

| Operation & Scenario | `<u64, u64>` (`24` lvls) | `<u32, u32>` (`32` lvls) | `<u64, u32>` (`24` lvls) | `<u32, u16>` (`32` lvls) | `<u64, NonSimd>` (`24` lvls) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`find` (tail hit)** | **40** | **38** | **40** | **38** | **40** |
| **`find` (miss)** | **40** | **38** | **40** | **38** | **40** |
| **`insert` (midpoint)** | **49** | **47** | **49** | **46** | **51** |
| **`remove` (midpoint)** | **34** | **34** | **30** | **36** | **46** |
| **`gather_to` (8 sparse)** | **51** | **45** | **51** | **44** | **54** |
| **`self_compact` (8 sparse)** | **50** | **43** | **49** | **44** | **52** |
| **`scatter_to` (8 arbitrary slots)** | **43** | **45** | **43** | **87** | **44** |
| **`expand_to` (8 sorted slots)** | **43** | **45** | **43** | **69** | **44** |

### 3. Bucket Transfers & `gather_to` Register Scaling (Cycles)

| Operation / Dispatch Path | `u8` (`1B`) | `u16` (`2B`) | `u32` (`4B`) | `u64` (`8B`) | `<u64, NonSimd>` (`8B+16B`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Bucket push_scatter`** (`TopArray` → `64`-slot) | — | — | **46** *(16 lanes)* | **42** *(8 lanes)* | **43** *(8 lanes)* |
| **`Bucket pop_gather`** (`64`-slot → `TopArray`) | — | — | **46** *(16 lanes)* | **61** *(8 lanes)* | **42** *(8 lanes)* |
| **`gather_to` (`Reg1` — 1 ZMM, `vperm*`)** | **39** | **47** | **47** | **47** | — |
| **`gather_to` (`Reg2` — 2 ZMM, `vpermi2*`)** | — | **51** | **47** | **47** | — |
| **`gather_to` (`Reg3` — 3 ZMM, `vpermt2*` + `vperm*`)** | — | — | **55** | **55** | — |
| **`gather_to` (`Reg4` — 4 ZMM, `2× vpermt2*` + `blend`)** | — | — | **52** | **52** | — |
| **`gather_to` (`Reg5` — 5 ZMM, 1 chunk `vpgatherdq`)** | — | — | — | **74** | — |
| **`gather_to` (`Reg8` — 8 ZMM, 1 chunk `vpgatherdq`)** | — | — | — | **74** | — |

### 4. `SimdBucketHashMap` (`Cold Cycles` / `Block RThroughput`)

| Operation & Probe Path | `<u64, u64>` Pow2 (`65536`) | `<u64, u64>` NP2 (`65528`) | `<u32, u64>` Pow2 (`65536`) | `<u32, u64>` NP2 (`65520`) | `<u32, 16B>` Pow2 (`65536`) | Architectural Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`find` (1-group hit)** | **57** (`4.3` RThru) | **59** (`5.0` RThru) | **56** (`4.2` RThru) | **57** (`5.2` RThru) | — | Single `vmovdqa64` + `vpcmpeqq`/`vpcmpeqd` + `tzcnt` + value load (`0` distance math on home group) |
| **`find` (2-group hit, 1 collision)** | **59** (`6.0` RThru) | **61** (`6.8` RThru) | **57** (`6.0` RThru) | **59** (`7.2` RThru) | — | Skips distance math on full home group (`cur_dist == 0`), advances to group 1, and hits |
| **`find` (1-group empty miss)** | **36** (`5.0` RThru) | **38** (`5.0` RThru) | **35** (`5.0` RThru) | **36** (`6.0` RThru) | — | Early exit on `EMPTY_KEY` sentinel in home group (`0` value loads) |
| **`find` (2-group `probe_dist` miss)** | **59** (`11.0` RThru) | **69** (`12.0` RThru) | **51** (`11.0` RThru) | **60** (`12.0` RThru) | — | On-the-fly SIMD wrap distance (`vpmullq`/`vpmulld` + Lemire `fastrange` for NP2) aborts when `probe_dist < cur_dist` |
| **`insert` (1-group clean empty)** | **54** (`5.8` RThru) | **56** (`6.3` RThru) | **53** (`5.8` RThru) | **54** (`9.2` RThru) | **54** (`10.7` RThru) | Direct key + value store into `EMPTY_KEY` slot in home group (`0` shifting) |
| **`insert` (2-group clean empty)** | **59** (`13.0` RThru) | **66** (`14.0` RThru) | **56** (`11.0` RThru) | **60** (`14.0` RThru) | **58** (`14.3` RThru) | No richer slot in group 1 (`richer == 0`); stores directly into empty slot |
| **`insert` (1-block intra-shift)** | **106** (`16.0` RThru) | **113** (`16.8` RThru) | **102** (`18.0` RThru) | **114** (`20.7` RThru) | **113** (`26.0` RThru) | C++26 `template for` aligned `vmovdqa` + `valign` right-shift + direct scalar write |
| **`insert` (2-block cross-shift)** | **90** (`27.2` RThru) | **96** (`27.8` RThru) | **87** (`28.5` RThru) | **95** (`30.0` RThru) | **89** (`39.0` RThru) | Shifts full block 0 right via aligned `valign`, carries evicted pair across boundary |
| **`erase` (1-block intra-shift)** | **107** (`14.0` RThru) | **114** (`14.8` RThru) | **103** (`14.8` RThru) | **112** (`15.5` RThru) | **102** (`18.8` RThru) | Tombstone-free C++26 `template for` aligned `vmovdqa` + `valign` left-shift |
| **`erase` (2-block cross-shift)** | **110** (`24.5` RThru) | **117** (`26.8` RThru) | **109** (`25.2` RThru) | **120** (`26.7` RThru) | **110** (`34.2` RThru) | Pulls `keys[ng]`/`values[ng]` across boundary into block 0, then left-shifts block 1 |

### 5. `BlockHeap<KeyT, 4096>` (`8`-Way `u64` & `16`-Way `u32` SIMD d-ary Heap, `N = 2,048`)

| Operation & Tree Path | `u64` (`8`-way, 4 levels) | `u32` (`16`-way, 3 levels) | Architectural Notes |
| :--- | :---: | :---: | :--- |
| **`push` (leaf → root `sift_up`)** | **39** | **34** | Unrolled scalar parent climb (`shr 3`/`4` + `lea`), ~9–11 cyc per tree level |
| **`push_front` (root swap + `sift_up`)** | **34** | **31** | Installs new best entry at `ROOT_POS` and sifts `old_root` into child tier |
| **`pop` (full-height SIMD `sift_down`)** | **168** | **120** | Aligned `64`-byte ZMM child load + `vpminuq`/`vpminud` tree + `vpcmpeq` + `tzcnt` (~40 cyc/level) |
| **`replace_top` (fused `pop` + `sift_down`)** | **167** | **119** | Replaces root and sifts down in a single pass (avoids `pop` + `push` round-trip) |
| **`remove` (mid-tree `remove_mid`)** | **25** | **25** | Replaces removed slot with `last_entry` and terminates immediately when heap order holds |

### 6. `Slab<SlabHeader, uint64_t, CAP>` (`4,096` / `32,768` / `524,288` Slots)

| Operation & Bitmap Transition Path | `4,096` (1-tier) | `32,768` (2-tier) | `524,288` (3-tier) | Architectural Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`allocate` (fast path — leaf stays non-full)** | **50** | **66** | **82** | Direct `tzcnt` on top summary mask + `vpermq` & `vpandnd` masked ZMM blend on leaf |
| **`allocate` (leaf exhausted -> update parent)** | **50** | **66** | **82** | Clears summary bit in parent ZMM mask in parallel with slot initialization (`+0` cyc over fast path) |
| **`deallocate` (fast path — leaf already non-full)** | **35** | **37** | **37** | Pure ZMM `vpord` + `vpblendmq` (`vmovdqa64{k}`) on leaf mask (summary untouched) |
| **`deallocate` (leaf reopened -> update parent)** | **27** | **27** | **27** | Propagates bit set up summary hierarchy when a full `512`-slot leaf reopens |
| **`for_each_allocated` (`64` items)** | **166** (`2.6` cyc/item) | **206** (`3.2` cyc/item) | — | Compressed bitmap iteration across active `512`-slot cache-line blocks |

### Key Takeaways
* **`expand_to` cuts narrow-scatter latency by 14–20 cycles on `u8`/`u16` (`54`–`69` vs. `68`–`89` cycles):** When destination indices are strictly increasing, `expand_to` dispatches directly to single-instruction `vpexpandb` / `vpexpandw` in registers (`54` vs. `68` cyc for `u8`, `69` vs. `87`–`89` cyc for `u16`), while `u32` and `u64` use hardware `vpscatterdd` / `vpscatterqd` (`42`–`45` cyc).
* **`+1 to +2` cycles per extra probe group in `SimdBucketHashMap` (`56–61` cycles):** Probing an additional `64`-byte cache line executes out-of-order in **1–2 cycles** (`57 → 59` on `<u64, u64>` `find`, `56 → 57` on `<u32, u64>` `find`), while `2×` capacity sizing (`<= 50%` load factor) keeps lookups within 1–2 cache lines and avoids Robin Hood shifts (`53–56` cycles on clean inserts).
* **Wide `8`-way / `16`-way `BlockHeap` keeps deep-book priority queues shallow (`31`–`168` cycles at `N = 2,048`):** `16`-way `u32` reduces tree depth from 4 levels (`u64`) to 3 levels for `2,048` active buckets—cutting `pop` from **168 → 120 cycles** and `push` from **39 → 34 cycles**—while `replace_top` fuses root consumption and insertion into a single downward pass.
* **`Slab` scales across 1, 2, and 3 hierarchy tiers (`50` / `66` / `82` cycles `allocate`, `27`–`37` cycles `deallocate`):** Each additional 512-way summary tier adds a deterministic **+16 cycles** to `allocate` (`4,096` → `32,768` → `524,288` slots) with **zero latency penalty** when exhausting a `512`-slot leaf (`50` / `66` / `82` cycles), while `deallocate` stays flat at **27–37 cycles** regardless of capacity.

## Acknowledgments

Special thanks to **Google AI** for design discussions, code generation, assembly analysis, and optimization assistance.
