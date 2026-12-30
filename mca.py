#!/usr/bin/env python3
import re
import subprocess
import sys

obj = sys.argv[1] if len(sys.argv) > 1 else "/tmp/lob_build/main.o"
cpu = sys.argv[2] if len(sys.argv) > 2 else "graniterapids"

disasm = subprocess.check_output(
    ["objdump", "-dr", "-C", "-M", "intel", "--no-show-raw-insn", obj], text=True
)

funcs = {}
cur_name, cur_ins = None, []
for line in disasm.splitlines():
    m = re.match(r"^([0-9a-f]+)\s+<(.+)>:$", line)
    if m:
        if cur_name and "[clone .cold]" not in cur_name:
            funcs[cur_name] = cur_ins
        cur_name, cur_ins = m.group(2), []
        continue
    if not line.strip():
        if cur_name and "[clone .cold]" not in cur_name:
            funcs[cur_name] = cur_ins
        cur_name = None
        continue
    if cur_name:
        rm = re.match(r"^\s*[0-9a-f]+:\s+R_X86_64_\w+\s+(.+)$", line)
        if rm and cur_ins:
            target_sym = re.sub(r"[+-]0x[0-9a-f]+$", "", rm.group(1)).strip()
            addr, ins, _ = cur_ins[-1]
            cur_ins[-1] = (addr, ins, target_sym)
            continue
        im = re.match(r"^\s*([0-9a-f]+):\s*(.+)$", line)
        if im:
            addr = int(im.group(1), 16)
            ins = re.sub(r"\s*(#|<).*$", "", im.group(2)).strip()
            cur_ins.append((addr, ins, None))

SKIP_RE = re.compile(r"^(endbr64|nop|data16|cs nop|xchg|vzeroupper|call)\b")
RET_RE  = re.compile(r"^(ret|leave)(\s|$)")
JMP_RE  = re.compile(r"^jmp\s+(?:0x)?([0-9a-f]+)")
JCC_RE  = re.compile(r"^(j[a-z]+)\s+(?:0x)?([0-9a-f]+)")

def run_mca(label: str, sub_str: str, mask: int = 0):
    print(f"==================== {label} ({cpu}, mask=0b{mask:b}) ====================")
    ins_list = next((v for k, v in funcs.items() if sub_str in k), None)
    if not ins_list:
        print(f"Symbol not found: {sub_str}\n")
        return

    ret_idx = next((idx for idx, (_, ins, _) in enumerate(ins_list) if RET_RE.match(ins)), len(ins_list))
    if ret_idx <= 6:
        rel_target = next((rel for _, ins, rel in ins_list[:ret_idx] if ins.startswith(("call", "jmp")) and rel in funcs), None)
        if rel_target:
            ins_list = funcs[rel_target]

    addr_to_idx = {addr: idx for idx, (addr, _, _) in enumerate(ins_list)}
    stream = [".intel_syntax noprefix"]
    trace = []
    i, bit, steps = 0, 0, 0

    while 0 <= i < len(ins_list) and steps < 2000:
        steps += 1
        _, ins, _ = ins_list[i]
        if RET_RE.match(ins):
            break
        jm = JMP_RE.match(ins)
        if jm:
            target = int(jm.group(1), 16)
            if target in addr_to_idx:
                i = addr_to_idx[target]
                continue
            break
        cm = JCC_RE.match(ins)
        if cm:
            op, target = cm.group(1), int(cm.group(2), 16)
            if target in addr_to_idx:
                t_idx = addr_to_idx[target]
                take = (mask >> bit) & 1
                trace.append(f"b{bit}:{op}({'T' if take else 'F'})")
                bit += 1
                if take:
                    i = t_idx
                    continue
            i += 1
            continue
        if ins and not SKIP_RE.match(ins):
            stream.append(ins)
        i += 1

    if trace:
        print("Branches:", " ".join(trace))
    out = subprocess.check_output(
        ["llvm-mca", f"-mcpu={cpu}", "--iterations=1", "--bottleneck-analysis"],
        input="\n".join(stream), text=True
    )
    print(out.split("Resources:")[0].rstrip() + "\n")

def run_top_mca():
    # --- TopBook (24 levels: u64 + QuoteData64, 3 ZMM regs) ---
    run_mca("TopBook::find (empty)",              "inspect_top_lower_bound(",     0b000000)
    run_mca("TopBook::find (reg-0)",              "inspect_top_lower_bound(",     0b000101)
    run_mca("TopBook::find (reg-1)",              "inspect_top_lower_bound(",     0b001111)
    run_mca("TopBook::find (reg-2)",              "inspect_top_lower_bound(",     0b110011)
    run_mca("TopBook::find (past end / miss)",    "inspect_top_lower_bound(",     0b011011)

    run_mca("TopBook::insert (reg-0)",            "inspect_top_insert(",          0b110)
    run_mca("TopBook::insert (reg-1)",            "inspect_top_insert(",          0b000)
    run_mca("TopBook::insert (reg-2)",            "inspect_top_insert(",          0b011)

    run_mca("TopBook::remove (reg-0)",            "inspect_top_remove(",          0b1100)
    run_mca("TopBook::remove (reg-1)",            "inspect_top_remove(",          0b0010)
    run_mca("TopBook::remove (reg-2)",            "inspect_top_remove(",          0b0011)

    run_mca("TopBook::gather_to (contiguous)",    "inspect_top_gather_to(",       0b0)
    run_mca("TopBook::gather_to (sparse)",        "inspect_top_gather_to(",       0b1)
    run_mca("TopBook::self_compact (contiguous)", "inspect_top_self_compact(",    0b0)
    run_mca("TopBook::self_compact (sparse)",     "inspect_top_self_compact(",    0b1)
    run_mca("TopBook::scatter_to (1-col)",        "inspect_top_scatter_to_1col(", 0b0)
    run_mca("TopBook::scatter_to (2-col)",        "inspect_top_scatter_to(",      0b0)

    # --- TopBookU32 (32 levels: u32 + u32, 2 ZMM regs) ---
    run_mca("TopBookU32::find (empty)",           "inspect_top_u32_find(",        0b0000)
    run_mca("TopBookU32::find (reg-0)",           "inspect_top_u32_find(",        0b0101)
    run_mca("TopBookU32::find (reg-1)",           "inspect_top_u32_find(",        0b1111)
    run_mca("TopBookU32::find (past end / miss)", "inspect_top_u32_find(",        0b1011)

    run_mca("TopBookU32::insert (reg-0)",         "inspect_top_u32_insert(",      0b00)
    run_mca("TopBookU32::insert (reg-1)",         "inspect_top_u32_insert(",      0b11)

    run_mca("TopBookU32::remove (reg-0)",         "inspect_top_u32_remove(",      0b00)
    run_mca("TopBookU32::remove (reg-1)",         "inspect_top_u32_remove(",      0b11)

    # --- MergedTop8 (8 levels: u64 + u32 + u64, 1 ZMM reg x 3 cols) ---
    run_mca("MergedTop8::find (empty)",           "inspect_merged8_find(",        0b000)
    run_mca("MergedTop8::find (reg-0)",           "inspect_merged8_find(",        0b101)
    run_mca("MergedTop8::find (past end / miss)", "inspect_merged8_find(",        0b111)

    run_mca("MergedTop8::insert (reg-0, 3-col)",  "inspect_merged8_insert(",      0b0)
    run_mca("MergedTop8::remove (reg-0, 3-col)",  "inspect_merged8_remove(",      0b0)

def run_spill_mca():
    # --- SpillBook (u64 price + QuoteData64, 64-slot buckets) ---
    run_mca("SpillBook::add_level (bucket hit)",       "inspect_spill_add_level(",        0b000000000110)
    run_mca("SpillBook::add_level (new bucket)",       "inspect_spill_add_level(",        0b000000000000)
    run_mca("SpillBook::update_level (in-place)",      "inspect_spill_update_level(",     0b000000000001)
    run_mca("SpillBook::remove_level (non-empty)",     "inspect_spill_remove_level(",     0b000000000011)
    run_mca("SpillBook::remove_level (empty bucket)",  "inspect_spill_remove_level(",     0b000000000001)
    run_mca("SpillBook::pop_front (partial bucket)",   "inspect_spill_pop_front(",        0b000000000000)
    run_mca("SpillBook::pop_front (drain bucket)",     "inspect_spill_pop_front(",        0b000000000010)
    run_mca("SpillBook::push_front (bucket hit)",      "inspect_spill_push_front(",       0b000000001100)
    run_mca("SpillBook::push_front (new bucket)",      "inspect_spill_push_front(",       0b000000000000)

    # --- SpillBookU32 (u32 price + u32 qty, 64-slot buckets) ---
    run_mca("SpillBookU32::add_level (bucket hit)",    "inspect_spill_u32_add_level(",    0b000000000011)
    run_mca("SpillBookU32::add_level (new bucket)",    "inspect_spill_u32_add_level(",    0b000000000000)
    run_mca("SpillBookU32::update_level (in-place)",   "inspect_spill_u32_update_level(", 0b000000000001)
    run_mca("SpillBookU32::remove_level (non-empty)",  "inspect_spill_u32_remove_level(", 0b000000000011)
    run_mca("SpillBookU32::remove_level (empty)",      "inspect_spill_u32_remove_level(", 0b000000000001)


def run_l2_mca():
    # --- Level2BookBuilder (u64 price, QuoteData64, MIN_LEVELS=16, TOP_CAPACITY=24) ---
    run_mca("L2::bid_insert (top append, empty)",         "inspect_l2_bid_insert(",     0b0000000011)
    run_mca("L2::bid_insert (top reg-0, no spill)",       "inspect_l2_bid_insert(",     0b0110100100)
    run_mca("L2::bid_insert (top full -> spill_tail)",    "inspect_l2_bid_insert(",     0b0010001100)
    run_mca("L2::bid_insert (spill bucket hit)",          "inspect_l2_bid_insert(",     0b0100011010)
    run_mca("L2::bid_update (top reg-0)",                 "inspect_l2_bid_update(",     0b0000000000)
    run_mca("L2::bid_update (spill bucket hit)",          "inspect_l2_bid_update(",     0b0000101010)
    run_mca("L2::bid_delta (top reg-0, keep)",            "inspect_l2_bid_delta(",      0b0000001100)
    run_mca("L2::bid_delta (top reg-0, zero -> remove)",   "inspect_l2_bid_delta(",     0b1100000100)
    run_mca("L2::bid_delta (spill bucket hit, keep)",     "inspect_l2_bid_delta(",      0b0001011010)
    run_mca("L2::bid_remove (top reg-0, no refill)",      "inspect_l2_bid_remove(",     0b0010000001)
    run_mca("L2::bid_remove (top reg-0 -> refill)",       "inspect_l2_bid_remove(",     0b0001010001)
    run_mca("L2::bid_remove (spill non-empty)",           "inspect_l2_bid_remove(",     0b0011101011)

    # --- Pre-indexed *_at fast paths (bypasses top.find) ---
    run_mca("L2::bid_insert_at (top reg-0, no spill)",    "inspect_l2_bid_insert_at(",  0b0000100000)
    run_mca("L2::bid_insert_at (top append, empty)",      "inspect_l2_bid_insert_at(",  0b0000101001)
    run_mca("L2::bid_insert_at (spill bucket hit)",       "inspect_l2_bid_insert_at(",  0b0000110101)
    run_mca("L2::bid_update_at (top reg-0)",              "inspect_l2_bid_update_at(",  0b0000000000)
    run_mca("L2::bid_update_at (spill bucket hit)",       "inspect_l2_bid_update_at(",  0b0000000101)
    run_mca("L2::bid_remove_at (top reg-0, no refill)",   "inspect_l2_bid_remove_at(",  0b0000100000)
    run_mca("L2::bid_remove_at (top reg-0 -> refill)",    "inspect_l2_bid_remove_at(",  0b0110101100)

    # --- Level2BookBuilderU32 (u32 price, QuoteData64, MIN_LEVELS=24, TOP_CAPACITY=32) ---
    run_mca("L2U32::bid_insert (top append, empty)",      "inspect_l2_u32_bid_insert(", 0b0000000011)
    run_mca("L2U32::bid_update (top reg-0)",              "inspect_l2_u32_bid_update(", 0b0000000000)
    run_mca("L2U32::bid_remove (top reg-0, no refill)",   "inspect_l2_u32_bid_remove(", 0b0001000001)


def run_l3_mca():
    # --- Level3BookBuilder (OrderMeta = void) ---
    run_mca("L3::bid_add (top existing level, append)",             "inspect_l3_bid_add(",         0x248)
    run_mca("L3::bid_add (top existing, tail full -> alloc chunk)",  "inspect_l3_bid_add(",         0x4348)
    run_mca("L3::bid_add (top new level, alloc chunk)",               "inspect_l3_bid_add(",         0x73088)
    run_mca("L3::ask_cancel (non-empty dense chunk)",               "inspect_l3_ask_cancel(",      0b00001010)
    run_mca("L3::ask_cancel (non-empty >8 orders)",                 "inspect_l3_ask_cancel(",      0b00010010)
    run_mca("L3::ask_cancel (sparse <=8 on top -> skip compact)",   "inspect_l3_ask_cancel(",      0xa2)
    run_mca("L3::ask_cancel (sparse <=8 spill -> self_compact)",    "inspect_l3_ask_cancel(",      0x59c2)
    run_mca("L3::ask_cancel (sparse <=8 spill -> merge_from)",      "inspect_l3_ask_cancel(",      0x2102)
    run_mca("L3::ask_cancel (empty chunk -> remove level)",         "inspect_l3_ask_cancel(",      0b00000110)
    run_mca("L3::modify (in-place ZMM update)",                       "inspect_l3_modify(",          0b00000010)
    run_mca("L3::bid_replace (same price, qty down -> in-place)",    "inspect_l3_bid_replace(",     0b00001010)
    run_mca("L3::bid_replace (same price, qty up -> re-queue)",      "inspect_l3_bid_replace(",     0x122)
    run_mca("L3::bid_replace (diff price -> cancel + add existing)", "inspect_l3_bid_replace(",     0x12e)    
    run_mca("L3::sweep_level (1 order, 1 chunk)",                     "inspect_l3_sweep_level(",     0b0110101010101010000)

    # --- Level3BookBuilder (OrderMeta = InspectOrderMeta, 8B) ---
    run_mca("L3Meta::bid_add (top existing level, append)",         "inspect_l3_meta_bid_add(",    0x648)
    run_mca("L3Meta::bid_add (top new level, alloc chunk)",           "inspect_l3_meta_bid_add(",    0x73088)
    run_mca("L3Meta::ask_cancel (non-empty dense chunk)",             "inspect_l3_meta_ask_cancel(", 0b00001010)
    run_mca("L3Meta::modify (in-place ZMM + meta)",                   "inspect_l3_meta_modify(",     0b00000010)
    run_mca("L3Meta::sweep_level (1 order, 1 chunk)",                 "inspect_l3_meta_sweep_level(",0b0110101010101010000)

    run_mca("L3Meta::bid_add (top existing, tail full -> alloc chunk)",  "inspect_l3_meta_bid_add(",     0x4348)
    run_mca("L3Meta::ask_cancel (sparse <=8 on top -> skip compact)",   "inspect_l3_meta_ask_cancel(",  0xa2)
    run_mca("L3Meta::ask_cancel (empty chunk -> remove level)",         "inspect_l3_meta_ask_cancel(",  0b00000110)
    run_mca("L3Meta::bid_replace (same price, qty down -> in-place)",    "inspect_l3_meta_bid_replace(", 0b00001010)
    run_mca("L3Meta::bid_replace (same price, qty up -> re-queue)",      "inspect_l3_meta_bid_replace(", 0x122)
    run_mca("L3Meta::bid_replace (diff price -> cancel + add existing)", "inspect_l3_meta_bid_replace(", 0x12e)

 
def run_composite_mca():
    # Full merge_top (start_level == 0 -> b0:je taken = 1, runs all 8 levels)
    MASK_1CHUNK = 0b1_010_010_010_010_010_010_010_011
    MASK_2CHUNK = 0b10_10000_10000_10000_10000_10000_10000_10000_11

    # --- CompositeBook::merge_top (8-level top-of-book aggregation) ---
    run_mca("CompositeBook::merge_top (3 u32, same tick)",    "inspect_composite_merge_3_u32_same(",    MASK_1CHUNK)
    run_mca("CompositeBook::merge_top (3 u32, diff tick)",    "inspect_composite_merge_3_u32_diff(",    MASK_1CHUNK)
    run_mca("CompositeBook::merge_top (3 mixed, diff tick)",  "inspect_composite_merge_mixed3(",        MASK_1CHUNK)
    run_mca("CompositeBook::merge_top (8 u32, same tick)",    "inspect_composite_merge_8_u32_same(",    MASK_1CHUNK)
    run_mca("CompositeBook::merge_top (8 u64, same tick)",    "inspect_composite_merge_8(",             MASK_1CHUNK)
    run_mca("CompositeBook::merge_top (8 mixed, diff tick)",  "inspect_composite_merge_8_mixed_diff(",  MASK_1CHUNK)
    run_mca("CompositeBook::merge_top (10 u32, same tick)",   "inspect_composite_merge_10_u32_same(",   MASK_1CHUNK)
    run_mca("CompositeBook::merge_top (10 u64, same tick)",   "inspect_composite_merge_10_u64_same(",   MASK_2CHUNK)
    run_mca("CompositeBook::merge_top (10 mixed, same tick)", "inspect_composite_merge_10(",            MASK_2CHUNK)

    # --- CompositeBook::insert (flattened venue_0 + incremental composite top-8) ---
    run_mca("CompositeBook::insert (3 u32, same tick)",       "inspect_composite_insert_3_u32_same(",   0x61)
    run_mca("CompositeBook::insert (8 u32, same tick)",       "inspect_composite_insert_8_u32_same(",   0x61)
    run_mca("CompositeBook::insert (8 mixed, diff tick)",     "inspect_composite_insert_8_mixed_diff(", 0x61)

    # --- CompositeBook::update (flattened venue_0 + in-place composite top-8) ---
    run_mca("CompositeBook::update (3 u32, same tick)",       "inspect_composite_update_3_u32_same(",   0b0)
    run_mca("CompositeBook::update (8 u32, same tick)",       "inspect_composite_update_8_u32_same(",   0b0)
    run_mca("CompositeBook::update (8 mixed, diff tick)",     "inspect_composite_update_8_mixed_diff(", 0b0)

    # --- CompositeBook::remove (flattened venue_0 + incremental composite top-8) ---
    run_mca("CompositeBook::remove (3 u32, same tick)",       "inspect_composite_remove_3_u32_same(",   0x40)
    run_mca("CompositeBook::remove (8 u32, same tick)",       "inspect_composite_remove_8_u32_same(",   0x40)
    run_mca("CompositeBook::remove (8 mixed, diff tick)",     "inspect_composite_remove_8_mixed_diff(", 0x40)

def run_l3_match_mca():
    # --- Level3BookBuilder Matching (FIFO & Pro-Rata, rem == 0) ---
    run_mca("L3::submit_bid FIFO (1 partial fill)",             "inspect_l3_submit_bid(",         0xa80)
    run_mca("L3::submit_bid FIFO (1 full fill -> level drain)",  "inspect_l3_submit_bid(",         0x740)
    run_mca("L3Meta::submit_bid FIFO (1 partial fill)",         "inspect_l3_meta_submit_bid(",    0x5dc0)
    run_mca("L3::submit_bid_prorata (full level -> FIFO path)",  "inspect_l3_submit_bid_prorata(",      0x10)
    run_mca("L3::submit_bid_prorata (1 order, dust == 0)",       "inspect_l3_submit_bid_prorata(",      0x1fffe00)
    run_mca("L3::submit_bid_prorata (4 orders, dust == 0)",      "inspect_l3_submit_bid_prorata(",      0x3fffca00)

    run_mca("L3Meta::submit_bid FIFO (1 partial fill)",         "inspect_l3_meta_submit_bid(",         0x5ec0)
    run_mca("L3Meta::submit_bid FIFO (1 full fill -> level drain)", "inspect_l3_meta_submit_bid(",      0x700)
    run_mca("L3Meta::submit_bid_prorata (full level -> FIFO)",   "inspect_l3_meta_submit_bid_prorata(", 0x10)
    run_mca("L3Meta::submit_bid_prorata (1 order, dust == 0)",   "inspect_l3_meta_submit_bid_prorata(", 0x2aaac00)
    run_mca("L3Meta::submit_bid_prorata (4 orders, dust == 0)",  "inspect_l3_meta_submit_bid_prorata(", 0x5555b777000)

def run_hashmap_mca():
    # --- SimdBucketHashMap<uint64_t, uint64_t, 65536> (1-reg key, 1-reg val) ---
    run_mca("HashMap<u64,u64>::find (1-group hit)",                 "inspect_hashmap_find(",         0x2)
    run_mca("HashMap<u64,u64>::find (2-group hit, 1 collision)",    "inspect_hashmap_find(",         0x10)
    run_mca("HashMap<u64,u64>::find (1-group empty miss)",          "inspect_hashmap_find(",         0x4)
    run_mca("HashMap<u64,u64>::find (2-group probe_dist miss)",     "inspect_hashmap_find(",         0xc0)

    run_mca("HashMap<u64,u64>::insert (1-group clean empty)",       "inspect_hashmap_insert(",       0xc)
    run_mca("HashMap<u64,u64>::insert (2-group clean empty)",       "inspect_hashmap_insert(",       0xc4)
    run_mca("HashMap<u64,u64>::insert (1-block intra-shift)",       "inspect_hashmap_insert(",       0x604)
    run_mca("HashMap<u64,u64>::insert (2-block cross-shift)",       "inspect_hashmap_insert(",       0x3204)

    run_mca("HashMap<u64,u64>::erase (2-group probe_dist miss)",    "inspect_hashmap_erase(",        0x9a)
    run_mca("HashMap<u64,u64>::erase (1-block intra-shift)",        "inspect_hashmap_erase(",        0x0)
    run_mca("HashMap<u64,u64>::erase (2-block cross-shift)",        "inspect_hashmap_erase(",        0x18)

    # --- SimdBucketHashMap<uint32_t, uint64_t, 65536> (1-reg u32 key, 2-reg u64 val) ---
    run_mca("HashMap<u32,u64>::find (1-group hit)",                 "inspect_hashmap32_find(",       0x2)
    run_mca("HashMap<u32,u64>::find (2-group hit, 1 collision)",    "inspect_hashmap32_find(",       0x10)
    run_mca("HashMap<u32,u64>::find (1-group empty miss)",          "inspect_hashmap32_find(",       0x4)
    run_mca("HashMap<u32,u64>::find (2-group probe_dist miss)",     "inspect_hashmap32_find(",       0xc0)

    run_mca("HashMap<u32,u64>::insert (1-group clean empty)",       "inspect_hashmap32_insert(",     0xc)
    run_mca("HashMap<u32,u64>::insert (2-group clean empty)",       "inspect_hashmap32_insert(",     0xc4)
    run_mca("HashMap<u32,u64>::insert (1-block intra-shift)",       "inspect_hashmap32_insert(",     0xa04)
    run_mca("HashMap<u32,u64>::insert (2-block cross-shift)",       "inspect_hashmap32_insert(",     0x14004)

    run_mca("HashMap<u32,u64>::erase (2-group probe_dist miss)",    "inspect_hashmap32_erase(",      0x9a)
    run_mca("HashMap<u32,u64>::erase (1-block intra-shift)",        "inspect_hashmap32_erase(",      0x0)
    run_mca("HashMap<u32,u64>::erase (2-block cross-shift)",        "inspect_hashmap32_erase(",      0x8)

    # --- Non-power-of-two NUM_GROUPS (Lemire fastrange: 8191 & 4095 groups) ---
    run_mca("HashMapNP2<u64,u64>::find (1-group hit)",              "inspect_hashmap_np2_find(",     0x2)
    run_mca("HashMapNP2<u64,u64>::find (2-group probe_dist miss)",  "inspect_hashmap_np2_find(",     0x190)
    run_mca("HashMapNP2<u64,u64>::insert (1-block intra-shift)",    "inspect_hashmap_np2_insert(",   0xc14)
    run_mca("HashMapNP2<u64,u64>::erase (2-group probe_dist miss)", "inspect_hashmap_np2_erase(",    0x13a)
    run_mca("HashMapNP2<u64,u64>::erase (1-block intra-shift)",     "inspect_hashmap_np2_erase(",    0x4)
    run_mca("HashMapNP2<u64,u64>::erase (2-block cross-shift)",     "inspect_hashmap_np2_erase(",    0x0)

    run_mca("HashMapNP2<u32,u64>::find (1-group hit)",              "inspect_hashmap32_np2_find(",   0x2)
    run_mca("HashMapNP2<u32,u64>::find (2-group probe_dist miss)",  "inspect_hashmap32_np2_find(",   0x190)
    run_mca("HashMapNP2<u32,u64>::insert (1-block intra-shift)",    "inspect_hashmap32_np2_insert(", 0x1414)
    run_mca("HashMapNP2<u32,u64>::erase (2-group probe_dist miss)", "inspect_hashmap32_np2_erase(",  0x13a)
    run_mca("HashMapNP2<u32,u64>::erase (1-block intra-shift)",     "inspect_hashmap32_np2_erase(",  0x4)
    run_mca("HashMapNP2<u32,u64>::erase (2-block cross-shift)",     "inspect_hashmap32_np2_erase(",  0x0)





def run_slab_mca():
    # --- Slab<int, uint64_t, 65536> (SLOT_COUNT = 8160, 2-tier 512-bit CacheLineMask) ---
    run_mca("Slab::allocate (fast path, leaf stays non-full)",   "inspect_slab_alloc(", 0x18)
    run_mca("Slab::allocate (leaf exhausted -> update tier2)",    "inspect_slab_alloc(", 0xc)
    run_mca("Slab::deallocate (fast path, leaf already non-full)", "inspect_slab_free(", 0x0)
    run_mca("Slab::deallocate (leaf reopened -> update tier2)",  "inspect_slab_free(",  0x1)

def run_heap_mca():
    # --- BlockHeap<uint64_t, 4096> (8-way) & BlockHeap<uint32_t, 4096> (16-way) ---
    run_mca("BlockHeap<u64>::push (no sift)",                 "inspect_heap64_push(",       0x1)
    run_mca("BlockHeap<u64>::push (1-level sift_up)",        "inspect_heap64_push(",       0x7)
    run_mca("BlockHeap<u64>::push_front (1-level sift_up)",  "inspect_heap64_push_front(", 0x2)
    run_mca("BlockHeap<u64>::pop (1-level 8-way sift_down)", "inspect_heap64_pop(",        0x1d)
    run_mca("BlockHeap<u64>::pop (2-level 8-way sift_down)", "inspect_heap64_pop(", 0x35)
    run_mca("BlockHeap<u64>::remove (1-level sift_down)",    "inspect_heap64_remove(",     0x1e)
    run_mca("BlockHeap<u32>::pop (1-level 16-way sift_down)","inspect_heap32_pop(",        0x1d)


# run_top_mca()
# run_spill_mca()
# run_l2_mca()
# run_l3_mca()
# run_composite_mca()
# run_l3_match_mca()
run_hashmap_mca()
# run_slab_mca()
# run_heap_mca()


