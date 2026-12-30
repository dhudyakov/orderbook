#!/usr/bin/env bash
set -euo pipefail

OBJ="${1:-/tmp/lob_build/main.o}"
CPU="${2:-graniterapids}"

run_mca() {
    local label="$1" sym="$2" mask="${3:-0}"
    echo "==================== $label ($CPU, mask=$mask) ===================="
    objdump -d -C -M intel --no-show-raw-insn "$OBJ" | awk -v sub_str="$sym" -v mask="$mask" '
        BEGIN { print ".intel_syntax noprefix"; m = mask + 0 }
        !done && /^[0-9a-f]+ </ && index($0, sub_str) > 0 && !index($0, "[clone .cold]") { active=1; next }
        active && /^$/ { active=0; done=1; next }
        active {
            addr = $1; sub(/:$/, "", addr)
            line = $0; sub(/^[[:space:]]*[0-9a-f]+:[[:space:]]*/, "", line); sub(/[[:space:]]*(#|<).*/, "", line)
            ins[n] = line; idx[addr] = n++
        }
        END {
            b = 0
            for (i = 0; i < n; ) {
                l = ins[i]
                if (l ~ /^(ret|leave)($|[[:space:]])/) break
                if (l ~ /^jmp[[:space:]]+(0x)?[0-9a-f]+/) {
                    t = l; sub(/^jmp[[:space:]]+(0x)?/, "", t); gsub(/[[:space:]]/, "", t)
                    if (t in idx) {
                        if (idx[t] > i) { i = idx[t]; continue }
                        take = int(m / (2 ^ b)) % 2
                        b++
                        if (take) { i = idx[t]; continue }
                    }
                    break
                }
                if (l ~ /^j[a-z]+[[:space:]]+(0x)?[0-9a-f]+/) {
                    t = l; sub(/^j[a-z]+[[:space:]]+(0x)?/, "", t); gsub(/[[:space:]]/, "", t)
                    if (t in idx) {
                        take = int(m / (2 ^ b)) % 2
                        b++
                        if (take) { i = idx[t]; continue }
                    }
                    i++; continue
                }
                if (l != "" && l !~ /^(endbr64|nop|data16|cs nop|xchg|vzeroupper|call)/) print l
                i++
            }
        }
    ' | llvm-mca -mcpu="$CPU" --iterations=1 --bottleneck-analysis | sed '/^Resources:/,$d'
}

# --- TopBook (MaskedArray) ---

# find (lower_bound): bit 0 = non-empty (jne L_non_empty), bit 1 = reg 0 hit (0..7), bit 2 = reg 1 hit (8..15), bit 3 = reg 2 hit (16..23)
run_mca "TopBook::find (empty)"                  "<inspect_top_lower_bound("       $((2#0000))  # bit 0 = 0: active_mask == 0 early exit
run_mca "TopBook::find (reg-0 hit)"              "<inspect_top_lower_bound("       $((2#0011))  # non-empty (1) + match in reg 0 (1)
run_mca "TopBook::find (reg-1 hit)"              "<inspect_top_lower_bound("       $((2#0101))  # non-empty (1) + skip reg 0 (0) + match in reg 1 (1)
run_mca "TopBook::find (reg-2 hit)"              "<inspect_top_lower_bound("       $((2#1001))  # non-empty (1) + skip reg 0 & 1 (00) + match in reg 2 (1)
run_mca "TopBook::find (past end / miss)"        "<inspect_top_lower_bound("       $((2#0001))  # non-empty (1) + fall through all 3 registers (000)

# insert: bit 0 = skip reg 2->1 carry, bit 1 = skip reg 1->0 carry
run_mca "TopBook::insert (3-reg cascade)"        "<inspect_top_insert("            $((2#00))    # worst-case shift across all 3 registers (reg 2 -> 1 -> 0)
run_mca "TopBook::insert (2-reg cascade)"        "<inspect_top_insert("            $((2#01))    # skip reg 2->1 carry (1), shift reg 1 -> 0 (0)
run_mca "TopBook::insert (1-reg fast)"           "<inspect_top_insert("            $((2#11))    # pos & end_idx in same register; direct masked valignq

# remove: bit 0 = skip reg 2->1 borrow, bit 1 = skip reg 1->0 borrow
run_mca "TopBook::remove (3-reg cascade)"        "<inspect_top_remove("            $((2#00))    # worst-case pull-down across all 3 registers (reg 2 -> 1 -> 0)
run_mca "TopBook::remove (2-reg cascade)"        "<inspect_top_remove("            $((2#01))    # skip reg 2->1 borrow (1), pull reg 1 -> 0 (0)
run_mca "TopBook::remove (1-reg fast)"           "<inspect_top_remove("            $((2#11))    # pos & last active in same register; direct masked valignq

# gather_to: bit 0 = 0 (contiguous vmovdqu64) vs. 1 (sparse vpgatherqd via gather_lanes)
run_mca "TopBook::gather_to (contiguous)"        "<inspect_top_gather_to("         $((2#0))     # (src_mask & (src_mask + 1)) == 0; direct masked load+store
run_mca "TopBook::gather_to (sparse)"            "<inspect_top_gather_to("         $((2#1))     # non-contiguous mask; gather_lanes + vpgatherqd

# self_compact: bit 0 = 0 (contiguous shift) vs. 1 (sparse in-place compaction)
run_mca "TopBook::self_compact (contiguous)"     "<inspect_top_self_compact("      $((2#0))     # contiguous surviving prefix/block; single vmovdqu64 move
run_mca "TopBook::self_compact (sparse)"         "<inspect_top_self_compact("      $((2#1))     # gaps in active_mask; gather_lanes compaction

# scatter_to: branchless AVX-512 vpscatterdq into 64-slot SpillBook bucket
run_mca "TopBook::scatter_to (1-col)"            "<inspect_top_scatter_to_1col("   $((2#0))     # scatter single column (QuoteData64)
run_mca "TopBook::scatter_to (2-col)"            "<inspect_top_scatter_to("        $((2#0))     # scatter both columns (PriceT + QuoteData64)

exit
# run_mca "SimdBucketHashMap::find (hit)"          "<inspect_hash_map_find("         1

# --- SpillBook ---
run_mca "SpillBook::add_level (bucket hit)"      "<inspect_spill_add_level("       1
run_mca "SpillBook::update_level (bucket hit)"   "<inspect_spill_update_level("    1
run_mca "SpillBook::remove_level (sift_down)"    "<inspect_spill_remove_level("    1
run_mca "SpillBook::pop_front (refill)"          "<inspect_spill_pop_front("       0
run_mca "SpillBook::push_front (bucket scatter)" "<void SpillBook<Slab<int, Bucket<unsigned long, QuoteData64>, 4194304ul>, 1ul, std::less<void> >::push_front<" 0

# --- Book (Top + Spill) ---
run_mca "Book::insert (top + spill_tail)"        "<inspect_book_insert("           0
run_mca "Book::update (top hit)"                 "<inspect_book_update("           1
run_mca "Book::remove (top + maybe_refill)"      "<inspect_book_remove("           1

# --- Level3BookBuilder ---
run_mca "Level3::on_bid_add (top hit)"           "<inspect_l3_bid_add("            0
run_mca "Level3::on_ask_cancel (non-empty)"      "<inspect_l3_ask_cancel("         1
run_mca "Level3::on_modify (in-place)"           "<inspect_l3_modify("             1
run_mca "Level3::for_each_order (sweep)"         "<inspect_l3_sweep_level("        1
run_mca "Level3::submit_bid (sweep)"             "<inspect_l3_submit_bid("         0

# --- Level3BookBuilder (with OrderMeta) ---
run_mca "Level3Meta::on_bid_add (top hit)"       "<inspect_l3_meta_bid_add("       0
run_mca "Level3Meta::on_ask_cancel (non-empty)"  "<inspect_l3_meta_ask_cancel("    1
run_mca "Level3Meta::on_modify (in-place)"       "<inspect_l3_meta_modify("        1
run_mca "Level3Meta::for_each_order (sweep)"     "<inspect_l3_meta_sweep_level("   1
run_mca "Level3Meta::submit_bid (sweep)"         "<inspect_l3_meta_submit_bid("    0

run_mca "Level3::prorata (sweep)"                "<inspect_l3_submit_bid_prorata(" 0

# --- CompositeBook ---
run_mca "CompositeBook::merge_top (3 mixed 32/64)" "<inspect_composite_merge_mixed3(" 0
run_mca "CompositeBook::merge_top (8 u64, 1 chunk)" "<inspect_composite_merge_8("      0
run_mca "CompositeBook::merge_top (10 mixed, 2 ch)" "<inspect_composite_merge_10("     0
