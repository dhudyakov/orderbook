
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


---


## Acknowledgments

Special thanks to **Google AI** for design discussions, assembly analysis, and optimization assistance.
