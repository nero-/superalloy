#!/usr/bin/env python3
"""R4 economics: MAC (4x M5 Ultra 256GB) vs RTX (4x RTX PRO 6000 Blackwell).
Anchor-driven. Measured anchors are INPUTS; the formulas only extend them to
concurrency and cluster sizes that were not measured. Every number in
R4-economics.md is printed by this file.

Anchors (measured, supplied):
  RTX 4x600W : DS4.1 C1 269  C16 986   prefill 21,800
               GLM   C1 333  C16 1,411  prefill 18,000
  Mac 1x256GB: DS4.1 74.4 tok/s @128k, prefill 2,980
               GLM   111.2 @4k, 75.0 @64k, prefill 1,892
  Mac cluster: 2 nodes 1.5-1.7x, 4 nodes 2.3-3.0x
               (Apple: 128B dense 3.04x, 816B MoE 1.47x, 2.33x over 2-node pipeline)
Capex: 4xRTX $56k street / $72k quoted; 4xMac256 $43k; 2xMac256 $21.5k.
"""
import math

ELEC = 0.30; AMORT = 3.0; H_FULL = 8760.0
RESALE_MAC = 0.40; RESALE_PC = 0.30

MEAS = {
 'B': dict(name='4x RTX PRO 6000 Blackwell',
           c1={'DS': 269.0, 'GLM': 333.0},
           c16={'DS': 986.0, 'GLM': 1411.0},
           prefill={'DS': 21800.0, 'GLM': 18000.0},
           capex_street=56000, capex_quoted=72000,
           p_load=2.40+0.40, p_idle=0.25, mem_gb=384.0, resale=RESALE_PC),
 'A1': dict(name='1x Mac Studio M5 Ultra 256GB',
            c1={'DS': 74.4, 'GLM': 111.2},        # DS @128k; GLM @4k
            glm_ctx={4096: 111.2, 65536: 75.0},   # measured GLM context curve
            prefill={'DS': 2980.0, 'GLM': 1892.0},
            p_load=4*0.350, p_idle=4*0.020, mem_gb=784*2**30/1e9, resale=RESALE_MAC),
}
# cluster multipliers, read as "vs one node"; (low, central, high)
SCALE = {'A2': dict(dec=(1.5, 1.6, 1.7), pf=(1.20, 1.40, 1.60), capex=21500),
         'A4': dict(dec=(2.30, 2.30, 3.04), pf=(1.47, 1.47, 3.04), capex=43000)}

MODELS = {'DS': dict(name='DeepSeek-V4.1-Flash', pa=30e9, active_gb=15.4, kv_kib=0.87),
          'GLM': dict(name='GLM-5.3-Flash', pa=10e9, active_gb=5.6, kv_kib=1.5)}


def alpha(tag):
    """PC concurrency exponent, fitted to the measured PC C1 -> C16 pair."""
    a = MEAS['B']
    return math.log(a['c16'][tag]/a['c1'][tag])/math.log(16.0)


# Mac concurrency exponent, measured on ONE node: 8 streams = 1.56x (DeepSeek)
# and 1.14x (GLM, suspect scheduler artifact).  alpha = ln(1.56)/ln(8) = 0.177.
ALPHA_MAC = 0.177
ALPHA_MAC_BAND = (0.055, 0.177, 0.468)   # GLM 1.14x | DS 1.56x | PC-like


def alpha_for(cfg, tag, alpha_mac=None):
    return ALPHA_MAC if cfg != 'B' else alpha(tag)


def mac_glm_curve(L):
    """GLM single-node decode vs context, log-log through the two measured points."""
    g = MEAS['A1']['glm_ctx']
    gam = math.log(g[4096]/g[65536])/math.log(65536/4096)
    return g[4096]*(L/4096.0)**(-gam)


def decode_rate(cfg, tag, C, L=8192, comp_cap=None, am=None):
    """tok/s for cfg in {'A1','A2','A4','B'}."""
    a = ALPHA_MAC if am is None else am
    if cfg == 'B':
        r1 = MEAS['B']['c1'][tag]
        return r1*C**alpha(tag) if C > 1 else r1
    r1 = MEAS['A1']['c1'][tag]
    if cfg != 'A1':
        r1 *= SCALE[cfg]['dec'][1]
    if tag == 'GLM':
        r1 *= mac_glm_curve(L)/mac_glm_curve(4096)
    r = r1*C**a if C > 1 else r1
    if comp_cap is not None and C > 1:
        r = min(r, comp_cap)
    return r


def comp_ceiling(cfg, tag, eff=0.07):
    """Aggregate decode ceiling = tensor peak x eff / (2 x active params)."""
    n = {'A1': 1, 'A2': 2, 'A4': 4}.get(cfg, 4)
    peak = 124.0*n if cfg != 'B' else 2015.0*4
    return peak*eff*1e12/(2*MODELS[tag]['pa'])


def prefill(cfg, tag, mult=None):
    if cfg == 'B':
        return MEAS['B']['prefill'][tag]
    if cfg == 'A1':
        return MEAS['A1']['prefill'][tag]
    return MEAS['A1']['prefill'][tag]*(mult if mult else SCALE[cfg]['pf'][1])


def capex(cfg, price='street'):
    if cfg == 'B':
        return MEAS['B']['capex_street' if price == 'street' else 'capex_quoted']
    return SCALE[cfg]['capex'] if cfg in SCALE else 43000


def resale(cfg):
    return MEAS['B']['resale'] if cfg == 'B' else RESALE_MAC


def power(cfg):
    if cfg == 'B':
        return MEAS['B']['p_load'], MEAS['B']['p_idle']
    n = {'A1': 1, 'A2': 2, 'A4': 4}.get(cfg, 4)
    return n*0.350, n*0.020


def annual(cfg, H, price='street'):
    cap = capex(cfg, price)*(1-resale(cfg))/AMORT
    pl, pi = power(cfg)
    pw = ELEC*(pl*H + pi*(H_FULL-H))
    return cap, pw, cap+pw


def per_M(cfg, R, H, price='street'):
    tot = annual(cfg, H, price)[2]
    return 1e6*tot/(R*3600.0*H)


if __name__ == '__main__':
    print("### alpha fitted to the measured PC C1->C16 pair")
    for t in ('DS', 'GLM'):
        print(f"  {t}: alpha={alpha(t):.3f}")

    print("\n### Mac GLM single-node context curve (log-log through 4k and 64k)")
    for L in (4096, 8192, 32768, 65536, 131072):
        print(f"  {L//1024:4d}k -> {mac_glm_curve(L):6.1f} tok/s")

    print("\n### DECODE tok/s  (8k / 128k) by concurrency; * = compute ceiling binding")
    for tag in ('DS', 'GLM'):
        for cfg in ('A2', 'A4', 'B'):
            cap = comp_ceiling(cfg, tag) if cfg != 'B' else None
            cells = []
            for C in (1, 8, 16, 32):
                r8 = decode_rate(cfg, tag, C, 8192, cap)
                r128 = decode_rate(cfg, tag, C, 131072, cap)
                star = '*' if (cap and r8 >= cap*0.999) else ' '
                cells.append(f"{r8:6.0f}/{r128:6.0f}{star}")
            tail = f"  cap {cap:6.0f}" if cap else ""
            print(f"  {cfg:3s} {tag:4s} C1 | C8 | C16 | C32: " + " | ".join(cells) + tail)

    print("\n### PREFILL tok/s, TTFT at 8k / 32k / 128k")
    for tag in ('DS', 'GLM'):
        for cfg in ('A2', 'A4', 'B'):
            r = prefill(cfg, tag)
            print(f"  {cfg:3s} {tag:4s} {r:7.0f} tok/s   {8192/r:5.2f} s / {32768/r:6.2f} s / {131072/r:7.2f} s")

    print("\n### $/1M OUTPUT tokens: 4h/day | 24/7   (B street $56k and quoted $72k)")
    for tag in ('DS', 'GLM'):
        for C in (1, 8, 16, 32):
            ra = decode_rate('A4', tag, C, 8192, comp_ceiling('A4', tag))
            rb = decode_rate('B', tag, C, 8192)
            print(f"  {tag:4s} C={C:2d}  R_A={ra:6.0f} R_B={rb:6.0f} | 4h: "
                  f"A {per_M('A4',ra,1460):6.2f}  B56 {per_M('B',rb,1460,'street'):6.2f}  B72 {per_M('B',rb,1460,'quoted'):6.2f}"
                  f" | 24/7: A {per_M('A4',ra,8760):6.2f}  B56 {per_M('B',rb,8760,'street'):6.2f}  B72 {per_M('B',rb,8760,'quoted'):6.2f}")

    print("\n### 2-node and 1-node Mac columns")
    for tag in ('DS', 'GLM'):
        for cfg in ('A1', 'A2'):
            for C in ((1,) if cfg == 'A1' else (1, 8, 16)):
                r = decode_rate(cfg, tag, C, 8192, comp_ceiling(cfg, tag))
                print(f"  {cfg} {tag:4s} C={C:2d} R={r:6.0f}  4h ${per_M(cfg,r,1460):5.2f}  24/7 ${per_M(cfg,r,8760):5.2f}")

    print("\n### $ per tok/s of single-stream decode (capex / tok/s)")
    for tag in ('DS', 'GLM'):
        for cfg in ('A2', 'A4', 'B'):
            r = decode_rate(cfg, tag, 1)
            print(f"  {cfg:3s} {tag:4s} {r:6.0f} tok/s  ${capex(cfg):6.0f} -> ${capex(cfg)/r:5.0f}/tok/s"
                  f"  (B at quoted: ${capex(cfg,'quoted')/r:5.0f})")

    print("\n### break-even concurrency C* where $/1M crosses")
    def cross(tag, H, price):
        prev = None
        for i in range(1, 300):
            C = i*0.25
            ra = decode_rate('A4', tag, C, 8192, comp_ceiling('A4', tag))
            rb = decode_rate('B', tag, C, 8192)
            d = per_M('A4', ra, H, price)-per_M('B', rb, H, price)
            w = 'A' if d < 0 else 'B'
            if prev and prev[1] != w:
                return f"{prev[0]:.2f}-{C:.2f} ({prev[1]}->{w})"
            prev = (C, w)
        return "none: " + (prev[1] + " throughout")
    for price in ('street', 'quoted'):
        for tag in ('DS', 'GLM'):
            print(f"  {price:6s} {tag:4s}: 4h/day {cross(tag,1460,price):26s} 24/7 {cross(tag,8760,price)}")

    print("\n### SENSITIVITY")
    def row(label, cfgA='A4', tag='DS', price='street', H=8760, C=16, eff=0.07):
        ra = decode_rate(cfgA, tag, C, 8192, comp_ceiling(cfgA, tag, eff))
        rb = decode_rate('B', tag, C, 8192)
        print(f"  {label:42s} R_A={ra:6.0f} R_B={rb:6.0f}  A ${per_M(cfgA,ra,H,price):5.2f}  B ${per_M('B',rb,H,price):5.2f}")
    row("reference C=16 24/7")
    row("quoted $72k", price='quoted')
    row("Mac e_dec 15%", eff=0.15)
    row("Mac e_dec 3%", eff=0.03)
    row("C=1 24/7", C=1)
    row("C=1 4h/day", C=1, H=1460)
    row("C=8 24/7", C=8)
    row("C=32 24/7", C=32)
    row("GLM C=16 24/7", tag='GLM')
    row("GLM C=16 24/7 quoted", tag='GLM', price='quoted')
    row("GLM C=1 24/7", tag='GLM', C=1)
    row("GLM C=32 24/7", tag='GLM', C=32)

    print("\n### capex x resale grid, DS C=16 24/7")
    ra = decode_rate('A4', 'DS', 16, 8192, comp_ceiling('A4', 'DS'))
    rb = decode_rate('B', 'DS', 16)
    for b_c in (56000, 72000):
        for res in ('40/30', '30/20', '0/0'):
            fa, fb = (0.6, 0.7) if res == '40/30' else ((0.7, 0.8) if res == '30/20' else (1.0, 1.0))
            ca = 1e6*(43000*fa/AMORT+ELEC*1.4*8760)/(ra*3600*8760)
            cb = 1e6*(b_c*fb/AMORT+ELEC*2.8*8760)/(rb*3600*8760)
            print(f"  A $43k / B ${b_c/1000:.0f}k  resale {res:5s}: A ${ca:5.2f}  B ${cb:5.2f}  -> {'A' if ca<cb else 'B'}")

    print("\n### power/energy split at 24/7")
    for cfg in ('A4', 'A2', 'B'):
        cap, pw, tot = annual(cfg, 8760)
        print(f"  {cfg}: capex ${cap:6.0f} + energy ${pw:6.0f} = ${tot:6.0f}/yr  (energy {100*pw/tot:2.0f}%)")

    print("\n### capacity")
    W = 298.1; E = 188.8*2**30/1e9
    print(f"  DeepSeek resident {W} GB; Engram {E:.0f} GB (unsharded)")
    for name, mem in (('A4 (784 GiB)', 842.0), ('A2 (392 GiB)', 421.0), ('B (384 GB)', 384.0)):
        free = mem-W
        eng = free >= E+10
        kv = free-(E if eng else 0)
        print(f"  {name:14s} free after weights {free:6.0f} GB; Engram resident {'yes' if eng else 'NO '};"
              f" KV {kv:5.0f} GB = {kv*1e9/(0.87*1024)/1e6:5.0f}M tokens")
