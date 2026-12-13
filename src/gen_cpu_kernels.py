#!/usr/bin/env python3
"""Emits the AVX2 kernels (GNU as, Intel syntax).

State per vector: P (+1 vertical deltas), M (-1 vertical deltas). One text byte costs 10 ops
(textbook Myers: 13), found by SAT search:
  s = P + (P&E)         x = M|E        g = x&~s
  h = ~M & (s|P|g)      complement of the +1 horizontal deltas leaving each row
  h = 2h                ... entering the row above
  P' = h&~g             M' = x&~h
Stacked blocks hold 63 rows. Match masks have bit 63 set in every table row, so bit 63 of s is
exactly the adder carry (the -1 delta leaving the block) and bit 63 of 2h is the +1 complement:
two right shifts hand both to the next block (14 ops).
"""
Y = lambda i: f"ymm{i}"
MAXR = 16

def step(p, m, e, T, mask=None, cm=None, cn=None, first=True, last=True):
    s, x, g, h = T
    o = [f"vpand {s},{p},{e}", f"vpor {x},{m},{e}", f"vpaddq {s},{s},{p}"]
    if not first: o.append(f"vpaddq {s},{s},{cm}")
    o += [f"vpandn {g},{s},{x}"]
    if not last: o.append(f"vpsrlq {cm},{s},63")
    o += [f"vpor {h},{s},{p}", f"vpor {h},{h},{g}", f"vpandn {h},{m},{h}", f"vpaddq {h},{h},{h}"]
    if not first: o.append(f"vpor {h},{h},{cn}")
    o += [f"vpandn {p},{g},{h}", f"vpandn {m},{h},{x}"]
    if not last: o.append(f"vpsrlq {cn},{h},63")
    if mask: o.append(f"vpand {p},{p},{mask}")
    return o

def emit(ops): print("\n".join(" " + o for o in ops))

# Rows below U need no mask: they hold only long words that continue upward.
# void stk{R}_{U}(text, n (multiple of 4, >0), rowoff, tbl, state, masks): four columns per pass.
#
# Instructions are listed in modulo-schedule order: block row h, column c starts at II*h + D*c, each
# instruction sits at a fixed offset inside its cell, and registers come from a linear scan over the
# result. A row spends 4*14 ops plus 4 loads/stores = 120 micro-ops, so 30 cycles at 4 per cycle.
# II, D and the offsets were found by a hill climb on measured time (Zen 1); it reaches that limit.
C, II, D = 4, 23, 13
PTR = ("rax", "rbx", "rbp", "r10")

def cell(h, c, R, U):
    """(start, op, result, sources, memory or immediate) for one block row and one column."""
    k, e, o = f"{h}_{c}", f"[{PTR[c]}+{32*h}]", []
    P, M = (lambda c: f"p{h}_{c}"), (lambda c: f"m{h}_{c}")
    def add(t, op, d, s, mem=None): o.append((t, op, d, s, mem))
    if c == 0:
        add(-1.5, "vmovdqa", P(0), [], f"[r8+{64*h}]"); add(-1.5, "vmovdqa", M(0), [], f"[r8+{64*h+32}]")
    s, t = "s" + k, 2
    add(0, "vpand", "a" + k, [P(c)], e); add(.5, "vpor", "x" + k, [M(c)], e); add(1, "vpaddq", s, ["a" + k, P(c)])
    if h: add(1, "vpaddq", "t" + k, [s, f"cm{h-1}_{c}"]); s, t = "t" + k, 3
    add(t, "vpandn", "g" + k, [s, "x" + k]); add(t, "vpor", "h" + k, [s, P(c)])
    if h < R - 1: add(t, "vpsrlq", "cm" + k, [s], "63")
    add(t + 1, "vpor", "i" + k, ["h" + k, "g" + k]); add(t + 2, "vpandn", "j" + k, [M(c), "i" + k])
    v = "k" + k; add(t + 3, "vpaddq", v, ["j" + k, "j" + k]); t += 4
    if h: add(t + .5, "vpor", "l" + k, [v, f"cn{h-1}_{c}"]); v = "l" + k; t += 1
    if h >= U: add(t, "vpandn", "q" + k, ["g" + k, v]); add(t + .5, "vpand", P(c + 1), ["q" + k], f"[r9+{32*h}]")
    else: add(t - .5, "vpandn", P(c + 1), ["g" + k, v])
    add(t + 1, "vpandn", M(c + 1), [v, "x" + k])
    if h < R - 1: add(t + 1, "vpsrlq", "cn" + k, [v], "63")
    if c == C - 1:
        t += h >= U
        add(t + 1, "store", None, [P(C)], f"[r8+{64*h}]"); add(t + 1, "store", None, [M(C)], f"[r8+{64*h+32}]")
    return o

def tile(R, U):
    todo = sorted((II*h + D*c + t, h, c, i, r) for h in range(R) for c in range(C)
                  for i, (t, *r) in enumerate(cell(h, c, R, U)))
    order, ready = [], set()
    while todo:  # offsets may put an instruction before its inputs: defer it
        late = []
        for x in todo:
            if ready.issuperset(x[4][2]): order.append(x[4]); ready.add(x[4][1])
            else: late.append(x)
        assert len(late) < len(todo); todo = late
    last = {v: i for i, (_, _, src, _) in enumerate(order) for v in src}
    free, reg, out = list(range(16)), {}, []
    for i, (op, d, src, mem) in enumerate(order):
        args = [Y(reg[v]) for v in src]
        free += [reg.pop(v) for v in dict.fromkeys(src) if last[v] == i]
        if op == "store": out.append(f"vmovdqa {mem},{args[0]}"); continue
        reg[d] = free.pop()  # raises if the schedule needs more than 16 registers
        out.append(f"{op} {Y(reg[d])}," + ",".join(args + [mem] * (mem is not None)))
    return out

def stack(R, U):
    print(f".globl stk{R}_{U}\n.hidden stk{R}_{U}\n.p2align 6\nstk{R}_{U}:\n push rbx\n push rbp\n1:")
    for c, (d, q) in enumerate(zip(("eax", "ebx", "ebp", "r10d"), PTR)):
        print(f" movzx {d},byte ptr [rdi+{c}]\n mov {d},[rdx+4*{q}]\n add {q},rcx")
    emit(tile(R, U))
    print(f" add rdi,{C}\n sub rsi,{C}\n jg 1b\n vzeroupper\n pop rbp\n pop rbx\n ret")

# void stkany_{M}(text, n, rowoff, tbl, state, masks, R): any height, one column per pass.
def stack_any(M):
    print(f".globl stkany_{M}\n.hidden stkany_{M}\n.p2align 6\nstkany_{M}:\n push rbx\n mov r10,[rsp+16]\n shl r10,5\n1:")
    print(" movzx eax,byte ptr [rdi]\n mov eax,[rdx+4*rax]\n add rax,rcx\n vpxor xmm4,xmm4,xmm4\n vpxor xmm5,xmm5,xmm5\n xor r11d,r11d\n.p2align 5\n2:")
    emit(["vmovdqa ymm0,[r8+2*r11]", "vmovdqa ymm1,[r8+2*r11+32]"]
         + step(Y(0), Y(1), "[rax+r11]", [Y(8+i) for i in range(4)], "[r9+r11]" if M else None, Y(4), Y(5), False, False)
         + ["vmovdqa [r8+2*r11],ymm0", "vmovdqa [r8+2*r11+32],ymm1"])
    print(" add r11,32\n cmp r11,r10\n jne 2b\n inc rdi\n dec rsi\n jg 1b\n vzeroupper\n pop rbx\n ret")

# void flat{K}(text, n>0, rowoff, tbl, state, masks): K vectors of independent 64-bit lanes.
# Vector k runs 3.5 slots behind vector k-1, which keeps all four vector pipes busy.
def flat(K):
    print(f".globl flat{K}\n.hidden flat{K}\n.p2align 6\nflat{K}:")
    regs = [(Y(2*k), Y(2*k+1)) for k in range(K)]
    for k, (p, m) in enumerate(regs): emit([f"vmovdqa {p},[r8+{64*k}]", f"vmovdqa {m},[r8+{64*k+32}]"])
    print(" add rdi,rsi\n neg rsi\n.p2align 5\n1: movzx eax,byte ptr [rdi+rsi]\n mov eax,[rdx+4*rax]")
    todo = []
    for k, (p, m) in enumerate(regs):
        for i, (t, op, d, src, mem) in enumerate((
                (-1, "vmovdqa", "e", (), f"[rcx+rax+{32*k}]"), (0, "vpand", "s", (p, "e"), None), (.5, "vpor", "x", (m, "e"), None),
                (1, "vpaddq", "s", ("s", p), None), (2, "vpandn", "g", ("s", "x"), None), (2, "vpor", "h", ("s", p), None),
                (3, "vpor", "h", ("h", "g"), None), (4, "vpandn", "h", (m, "h"), None), (5, "vpaddq", "h", ("h", "h"), None),
                (6, "vpandn", p, ("g", "h"), None), (6, "vpandn", m, ("h", "x"), None), (7, "vpand", p, (p,), f"[r9+{32*k}]"))):
            todo.append((t + 3.5*k, k, i, op, d, src, mem))
    todo.sort(key=lambda x: x[:3])
    uses = {(k, d): n for n, (_, k, _, _, _, src, _) in enumerate(todo) for d in src}
    free, reg = list(range(2*K, 16)), {}
    name = lambda k, v: v if v.startswith("ymm") else Y(reg[k, v])
    for n, (_, k, _, op, d, src, mem) in enumerate(todo):
        args = [name(k, v) for v in src] + [mem] * (mem is not None)
        for v in set(src):
            if (k, v) in reg and uses[k, v] == n: free.append(reg.pop((k, v)))
        if not d.startswith("ymm") and (k, d) not in reg: reg[k, d] = free.pop(0)
        print(f" {op} {name(k, d)}," + ",".join(args))
    print(" inc rsi\n jnz 1b")
    for k, (p, m) in enumerate(regs): emit([f"vmovdqa [r8+{64*k}],{p}", f"vmovdqa [r8+{64*k+32}],{m}"])
    print(" vzeroupper\n ret")

print("# generated by gen_cpu_kernels.py\n.intel_syntax noprefix\n.text")
for R in range(1, MAXR + 1):
    for U in range(R + 1): stack(R, U)
for M in (0, 1): stack_any(M)
for K in (1, 2, 3, 4): flat(K)
print(".section .data.rel.ro,\"aw\",@progbits\n.p2align 3\n.globl stk_table\n.hidden stk_table\nstk_table:")
for R in range(MAXR + 1):
    for U in range(MAXR + 1): print(f" .quad stk{R}_{U}" if 0 < R >= U else " .quad 0")
print('.section .note.GNU-stack,"",@progbits')
