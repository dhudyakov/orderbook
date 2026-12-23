
## Technical Architecture & Design Advantages

### 1. Zero-Allocation Compile-Time Capacity
* **Deterministic Memory Footprint:** Every data structure (`MaskedArray`, `SpillBook`, `SimdBucketHashMap`, `ChunkPool`, and `[[indeterminate]]` stack scratch buffers) is statically bounded via compile-time template parameters (`TOP_CAPACITY`, `MAX_BUCKETS`, `MAX_CHUNKS`, `MAX_ORDER_SLOTS`), eliminating dynamic heap allocations, page faults, and allocator jitter on the hot path.

### 2. Hybrid Two-Tier Price Index (`MaskedArray` + Shallow SIMD d-ary Heap)
* **Register-Resident Top Tier (`MaskedArray`):** The top 32 price levels are stored in a 64-byte-aligned Struct-of-Arrays (SoA) array (`4 × 512`-bit ZMM registers for prices). Lookups (`vpcmpleuq`/`vpcmpeqq`), ordered shifts (`valignq` + `pdep`/`pext`), and best-level sweeps execute directly across ZMM registers without pointer chasing.
* **Shallow SIMD d-ary Spill Heap (`SpillBook`):** Deeper price levels overflow into a wide **d-ary heap** (`8`-way / `16`-way branching factor aligned to 64-byte ZMM cache lines) paired with an AVX-512 open-addressed hash table (`SimdBucketHashMap`). During `sift_down`, all sibling children fit in a single ZMM register and are compared in parallel via AVX-512 vector instructions (`vpminuq`/`vpmaxuq` + `vpcmpeqq` + `tzcnt`) rather than scalar binary-heap branching. Combined with `64`-tick bucket grouping (`price >> 6`), the heap stays 1–3 levels deep even across thousands of price levels.
* **Single-Operation Gather/Scatter Spill & Refill with Hysteresis:** Transfers between the top array and spill heap use asymmetric thresholds (`MAX_SPILL = 8`, `REFILL_THRESHOLD = 22`) to prevent boundary oscillation. Because `64`-tick bucket grouping maps contiguous price levels into the same bucket slot layout (`price & 63`), `spill_tail` (`push_front`) and `maybe_refill` (`pop_up_to`) move an entire batch of levels in **one masked AVX-512 scatter/gather operation** rather than per-level scalar moves or heap updates.


### 3. Unrolled Linked List Order Queues (`64`-Order SoA Chunks)
* **Unrolled Linked List (`std::hive`-style chunking):** Instead of per-order doubly linked list nodes (which incur 16 bytes of pointer overhead per order and cache misses on traversal), each price level chains fixed `64`-slot chunks (`OrderChunk`) allocated from a preallocated `ChunkPool`.
* **SoA Layout + Cold Metadata Separation:** Inside each chunk, `OrderIdT` and `QtyT` are stored in separate contiguous SoA arrays alongside a `64`-bit `active_mask`. Optional per-order `OrderMeta` is stored out-of-line in `SimdBucketHashMap` (`OrderMeta = void` compiles to zero overhead), keeping hot sweep and volume-aggregation cache lines free of cold payload bytes.
* **`O(1)` Bit-Reset Cancellation & In-Place Modification:** Canceling an order clears a single bit in `active_mask` and unlinks the chunk only when `active_mask == 0`. In-place quantity modifications (`on_modify`) resolve `(chunk_idx, slot)` via `SimdBucketHashMap` and update `QtyT` directly in the SoA slot without unlinking or disturbing FIFO time priority.
* **SIMD Iteration & Aggregation:** Sweeps and pro-rata volume calculations (`vpaddd`/`vpaddq` + `popcnt`) process up to 64 orders per chunk using masked ZMM loads/stores (`vpcompressd`/`vpcompressq`).

### 4. Cache-Line-Aligned AVX-512 Hash Map (`SimdBucketHashMap`)
* Maps `OrderIdT` to `(chunk_idx, slot)` (and optional `OrderMeta`) using open addressing with `8`-key (`64`-byte cache-line) probe buckets.
* Each probe step evaluates all 8 keys in parallel via `vpcmpeqq` against the target key and `EMPTY`/`TOMBSTONE` sentinels, resolving slots with `tzcnt`.


## Microarchitectural Performance (`llvm-mca`)

### Analysis Methodology & Branch Modeling

Static cycle and throughput measurements are collected using **`llvm-mca`** targeting **Intel Granite Rapids** (`-march=graniterapids`, GCC 16 `-std=c++26 -O3`, `llvm-mca -mcpu=graniterapids --iterations=1`):

* **In-Core L1 Execution Model:** `llvm-mca` models instruction dispatch, register renaming, execution port pressure, and dependency latencies assuming **L1-resident data** and **zero branch misprediction penalties** (L2/DRAM cache misses and speculative branch misprediction recovery are not simulated).
* **Linearized Straight-Line Traces:** Because `llvm-mca` does not simulate dynamic branch prediction or follow backward loop edges, each compiled function is extracted from `objdump` into a single straight-line basic-block sequence with out-of-line cold error blocks (`[clone .cold]`) excluded:
  * **Fast-Path Hit Traces (`hot_hit`):** Follows the primary forward SIMD / hash-map match jump (`jne`) into the L1 hot path and treats subsequent conditional branches as fall-throughs.
  * **Sequential Layout Traces (`linear`):** Treats all conditional jumps as non-taken fall-throughs along the compiler's primary layout.

---

### Cycle & Throughput Breakdown (`uint64_t` Price, `TOP_CAPACITY = 24`)

#### 1. `TopBook` Primitives (`MaskedArray` — 3 AVX-512 Registers = 24 Levels)

| Operation & Executed Path | Total Cycles | Instructions | Block RThroughput | Verified Instructions Executed |
| :--- | :---: | :---: | :---: | :--- |
| **`lower_bound` (register-0 hit)** | **22** | 19 | 5.0 | Loads occupancy mask, compares 8 prices in reg-0 (`vpcmpleuq` / `vpcmpeqq`), extracts index (`tzcnt`). |
| **`insert` (in-register shift)** | **45** | 59 | 10.3 | Shifts price and `QuoteData64` registers right (`valignq` + `vmovdqa64`), updates occupancy mask (`pdep`). |
| **`remove` (in-register shift)** | **42** | 53 | 9.7 | Shifts price and `QuoteData64` registers left (`valignq` + `vmovdqa64`), clears bit via BMI2 (`pext`). |

#### 2. `SpillBook` Primitives (Bucketed Bitmask + AVX-512 Heap)

| Operation & Executed Path | Total Cycles | Instructions | Block RThroughput | Verified Instructions Executed |
| :--- | :---: | :---: | :---: | :--- |
| **`add_level` (bucket hit)** | **62** | 71 | 12.7 | Probes `SimdBucketHashMap` (`vpcmpeqq` + `tzcnt`), masked AVX-512 store into bucket (`vmovdqa64 {k2}`), sets bucket bit (`or`). |
| **`update_level` (bucket hit)** | **61** | 49 | 7.7 | Computes 64-tick bucket key (`shr 6`), probes `SimdBucketHashMap` (`vpcmpeqq` + `tzcnt`), checks bucket bit (`bt`). |
| **`remove_level` (bucket remains non-empty)** | **62** | 68 | 12.5 | Probes `SimdBucketHashMap`, clears level bit (`rol` + `and`), confirms bucket remains non-empty (`cmp 0`), returns. |

#### 3. `TopBook` <-> `SpillBook` Batch Transfers (8-Level Register Granularity)

| Operation & Executed Path | Total Cycles | Instructions | Block RThroughput | Verified Instructions Executed |
| :--- | :---: | :---: | :---: | :--- |
| **`TopBook::gather_to` (evict 8 levels)** | **60** | 17 | 7.0 | Compresses active tail lanes (`vpcompressb`) and gathers up to 8 evicted levels (`vpgatherdq`). |
| **`SpillBook::push_front` (bucket hit -> scatter)** | **48** | 49 | 8.5 | Probes `SimdBucketHashMap` for existing bucket (`vpcmpeqq` + `tzcnt`), computes bucket offset, jumps to `vpscatterdq` scatter block. |
| **`SpillBook::pop_up_to` (pop up to 8 best levels)** | **76** | 64 | 14.5 | Reads top heap bucket, extracts up to 8 set bits (`pdep` + `vpcompressb`), gathers payloads (`vpgatherdq`), reconstructs prices in-register (`vpmovzxbq` + `vpaddq`), clears bucket bits. |
| **`TopBook::scatter_from` (write up to 8 levels)** | **31** | 9 | 5.2 | Scatters up to 8 refilled levels (`vpscatterdq`) into `TopBook` slots and updates occupancy mask. |

#### 4. End-to-End Level-2 Order Book (`Book` / `Level2BookBuilder`)

`Level2BookBuilder` forwards directly to `Book` with an 8-byte `LevelData` payload (`{uint32_t qty, uint32_t order_count}`):

| Operation & Executed Path | Total Cycles | Instructions | Block RThroughput | Verified Instructions Executed |
| :--- | :---: | :---: | :---: | :--- |
| **`insert` (Top-of-Book hit, non-full)** | **60** | 115 | 20.0 | Searches all 3 `TopBook` price registers (`vpcmpleuq`), shifts keys/values in-register (`valignq`), updates occupancy mask (`pdep`). |
| **`update` / `delta` (Top register-0 hit)** | **61** | 39 | 7.0 | Finds level in reg-0 (`vpcmpleuq`), extracts `LevelData` (`vpcompressq`), mutates in place, masked store (`vmovdqa64 {k1}`). |
| **`remove` (Top hit + 8-level refill + `Slab` free)** | **95** | 215 | 40.3 | Removes from `TopBook`, gathers 8 levels from `SpillBook` (`pdep` + `vpcompressb` + `vpgatherdq`), pops empty heap bucket, erases from `SimdBucketHashMap`, frees `Slab` slot (`bts`). |

#### 5. End-to-End Level-3 Order Book & Matching Engine (`Level3BookBuilder`)

| Operation & Executed Path | `void` Metadata | 8-Byte `OrderMeta` | Verified Instructions Executed |
| :--- | :---: | :---: | :--- |
| **`on_bid_add` (Top hit, complete)** | **78 cycles** | — | Searches `TopBook` (`vpcmpnltuq` + `tzcnt`), allocates `OrderChunk` slot (`lzcnt` + `bts`), masked AVX-512 stores (`OrderIdT` + `QtyT`), inserts into `SimdBucketHashMap`. |
| **`on_ask_cancel` (chunk non-empty)** | **61 cycles** | **62 cycles** | Probes `SimdBucketHashMap` (`vpcmpeqq` + `tzcnt`), tombstones slot (`sbb`), clears `OrderChunk` bit (`rol` + `and`), returns. |
| **`on_modify` (in-place)** | **62 cycles** | **75 cycles** | Probes `SimdBucketHashMap`, updates `QtyT` via masked AVX-512 store (`vmovdqa32 {k1}`) (plus `OrderMeta` store when present). |
| **`submit_bid` (FIFO partial match, hot path)** | **81 cycles** | — | Reads best ask (`vmovdqa32` + `vpcompressq`), compresses head chunk IDs/qtys (`vpcompressd` + `vpcompressq`), fills resting order, masked AVX-512 store (`vmovdqa32 {k5}`). |
| **`submit_bid` (FIFO match + resting bid insert)** | — | **142 cycles** | Executes FIFO partial match + `OrderMeta` update, then falls through into resting bid insertion across `TopBook` / `SpillBook`. |
| **`prorata` (64-order SIMD sum + 1st pro-rata share)** | **113 cycles** | — | Sums all 64 `OrderChunk` quantities in 4 masked AVX-512 passes (`kshiftrq` + `vmovdqa32` + `vpaddd`), computes pro-rata floor fill (`imul` + `div`), records remainder entry. |

---


## Acknowledgments

Special thanks to **Google AI** for design discussions, code generation, assembly analysis, and optimization assistance.
