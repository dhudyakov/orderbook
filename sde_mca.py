import os
import re
import subprocess
import sys

if len(sys.argv) < 2:
    sys.exit(f"Usage: {sys.argv[0]} <executable>")

CPU     = os.environ.get("CPU", "graniterapids")
SDE     = os.path.expanduser(os.environ.get("SDE", "~/sde/sde64"))
PATTERN = os.environ.get("PATTERN", r"\btrace_[a-zA-Z0-9_]+")
EXE     = os.path.expanduser(sys.argv[1])
TRACE_FILE = "debugtrace.out"

SKIP_RE = re.compile(r"^(endbr64|nop|data16|cs nop|xchg|vzeroupper|ret|leave|jmp|j[a-z]+|call|syscall)\b")

# 1. Build address -> Intel asm lookup from objdump
objdump_out = subprocess.check_output(
    ["objdump", "-d", "-C", "-M", "intel", "--no-show-raw-insn", EXE], text=True
)
offset_to_asm = {}
for line in objdump_out.splitlines():
    m = re.match(r"^\s*([0-9a-f]+):\s+(.+)$", line)
    if m:
        off = int(m.group(1), 16)
        asm = re.sub(r"\s*(#|<).*$", "", m.group(2)).strip()
        offset_to_asm[off] = asm

# 2. Discover all matching `trace_*` entry offsets and `main` offset from nm -n -C
nm_out = subprocess.check_output(["nm", "-n", "-C", EXE], text=True)
main_off = None
func_labels = {}
func_order = []
pat_re = re.compile(PATTERN)

for line in nm_out.splitlines():
    m = re.match(r"^([0-9a-f]+)\s+[tTwW]\s+(.+)$", line)
    if not m:
        continue
    off, sym = int(m.group(1), 16), m.group(2)
    if sym.startswith("_Z") or "[clone .cold]" in sym:
        continue
    if sym == "main" or sym.startswith("main("):
        main_off = off
    if pat_re.search(sym):
        fs_matches = re.findall(r"FixedString<[^>]+>\{+([^}]+)\}+", sym)
        if fs_matches:
            # Prefer the reflected "<Type>::<Name>" label if present, else the first FixedString
            decoded = [
                "".join(chr(int(c)) for c in re.findall(r"\(char\)(\d+)", blk) if int(c) != 0)
                for blk in fs_matches
            ]
            clean = next((s for s in decoded if "::" in s), decoded[0])
            clean = (
                clean.replace("unsigned long", "u64")
                .replace("unsigned int", "u32")
                .replace("unsigned short", "u16")
                .replace("unsigned char", "u8")
            )
        else:
            clean = sym.split("(", 1)[0].strip()

        func_labels[off] = clean
        func_order.append(off)

if not func_labels or main_off is None:
    raise RuntimeError(f"Missing matching /{PATTERN}/ or `main` symbols in {EXE}")

# 3. Run binary under Intel SDE with -odebugtrace, LD_BIND_NOW=1, and -pt -dt_memory -pt 0
if os.path.exists(TRACE_FILE):
    os.remove(TRACE_FILE)

env = os.environ.copy()
env["LD_BIND_NOW"] = "1"
subprocess.run(
    [
        SDE, "-gnr",
        "-env", "LD_BIND_NOW", "1",
        "-odebugtrace", TRACE_FILE,
        "-pt", "-dt_memory", "-pt", "0",
        "--", EXE,
    ],
    check=True,
    env=env,
)

# 4. Fast single-pass stream over debugtrace.out (O(1) RAM, 2000-insn hard safety cap)
main_page_off = main_off & 0xFFF
base_addr = None
traces = {}
active_func = None
entry_rsp = None
last_rsp = None

with open(TRACE_FILE, "r") as f:
    for line in f:
        if not line.startswith("INS 0x"):
            continue

        pc = int(line[4:22], 16)

        if base_addr is None:
            if pc < 0x700000000000 and (pc & 0xFFF) == main_page_off:
                cand_base = pc - main_off
                if (cand_base & 0xFFF) == 0:
                    base_addr = cand_base
            if "rsp = " in line:
                rsp_idx = line.index("rsp = ") + 6
                last_rsp = int(line[rsp_idx:].split(",", 1)[0], 16)
            continue

        off = pc - base_addr

        if active_func is None:
            if off in func_labels and last_rsp is not None:
                active_func = off
                entry_rsp = last_rsp
            else:
                if "rsp = " in line:
                    rsp_idx = line.index("rsp = ") + 6
                    last_rsp = int(line[rsp_idx:].split(",", 1)[0], 16)
                continue

        if "rsp = " in line:
            rsp_idx = line.index("rsp = ") + 6
            last_rsp = int(line[rsp_idx:].split(",", 1)[0], 16)

        if last_rsp > entry_rsp:
            active_func = None
            entry_rsp = None
            continue

        asm = offset_to_asm.get(off)
        if asm is None:
            body = line.split("|", 1)[0]
            asm = body[37:].strip()

        if asm and not SKIP_RE.match(asm):
            buf = traces.setdefault(active_func, [])
            buf.append(asm)
            if len(buf) > 5000:
                raise RuntimeError(
                    f"Trace runaway in {func_labels[active_func]} (>2000 insns); "
                    f"last_rsp={hex(last_rsp)}, entry_rsp={hex(entry_rsp)}, last_asm={asm}"
                )


if base_addr is None:
    raise RuntimeError("Could not determine PIE load base from debugtrace.out")

# 5. Run llvm-mca on each captured function trace
for func_start in func_order:
    insns = traces.get(func_start)
    if not insns:
        continue
    label = func_labels[func_start]
    print(f"==================== {label} ({CPU}, {len(insns)} insns) ====================")
    mca_input = "\n".join([".intel_syntax noprefix"] + insns)
    out = subprocess.check_output(
        [
            "llvm-mca",
            f"-mcpu={CPU}",
            "--iterations=1",
            "--skip-unsupported-instructions=parse-failure",
        ],
        input=mca_input,
        text=True,
    )
    print(out.split("Resources:")[0].rstrip() + "\n")
