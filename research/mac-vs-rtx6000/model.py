#!/usr/bin/env python3
"""R4 economics model: A = 4x Mac Studio M5 Ultra 256GB, B = 4x RTX PRO 6000 Blackwell 96GB.
Every function and constant here is transcribed into R4-economics.md."""
import math

# ---------- model constants ----------
DS_ACTIVE_GB = 17.0      # DeepSeek V4.1 Flash active bytes/token: 65 tok/s @ 1,092 GB/s
GLM_ACTIVE_GB = 5.6      # GLM 5.3 Flash: ~10B active @ 4.5 bits  (ESTIMATE)
DS_PA = 30e9             # active params/token  (17 GB @ ~4.5 bits)
GLM_PA = 10e9
DS_KV_KIB = 0.87         # KV KiB/token (19 GiB / 22.3M tokens)
GLM_KV_KIB = 1.5         # KV KiB/token  (ESTIMATE, range 0.5-2.0)
N_COLL = 122             # collectives per decode token (2/layer x 61 layers)
ALPHA = 0.444            # MoE weight-sharing exponent, pinned to Spark C16 = 300 tok/s
CHUNK = 2048
HID = 7168               # hidden size used for the prefill activation-traffic term
ELEC = 0.30              # $/kWh
AMORT = 3.0              # years
H_FULL = 8760.0

P = {
 'A': dict(name='4x Mac Studio M5 Ultra 256GB', capex=43000, bw=4568.0,
           prefill_peak=4*223.0, prefill_prec='int8 TOPS',
           dec_peak=4*124.0, eff_dec=0.07,
           coll_us=64.0, launch_ms=0.50, resale=0.40,
           p_load=4*0.350, p_idle=4*0.020, mem_gb=4*228.0, fabric_gbs=3.0),
 'B': dict(name='4x RTX PRO 6000 Blackwell 96GB', capex=72000, bw=7168.0,
           prefill_peak=4*2015.0, prefill_prec='FP4 dense TFLOPS',
           dec_peak=4*2015.0, eff_dec=0.15,
           coll_us=20.0, launch_ms=0.10, resale=0.30,
           p_load=2*1.400, p_idle=0.250, mem_gb=384.0, fabric_gbs=40.0),
}
MODELS = {'DeepSeek-V4.1-Flash': dict(active_gb=DS_ACTIVE_GB, pa=DS_PA, kv_kib=DS_KV_KIB),
          'GLM-5.3-Flash':       dict(active_gb=GLM_ACTIVE_GB, pa=GLM_PA, kv_kib=GLM_KV_KIB)}


def capex_annual(p, O=None):
    O = O or {}
    return p['capex']*(1-p['resale'])/O.get('amort', AMORT)


# ---------- decode ----------
def t_step(p, m, L, C=1, h=0.8, O=None):
    O = O or {}
    alpha = O.get('alpha', ALPHA)
    g = 1.0 if C == 1 else C**alpha
    t_w = m['active_gb']*g/p['bw']*1000.0                       # ms
    t_coll = N_COLL*p['coll_us']/1000.0                          # ms, serial
    t_attn = C*(L*m['kv_kib']*1024)/1e9/p['bw']*1000.0           # ms
    tot = t_w + (1-h)*t_coll + p['launch_ms'] + t_attn
    return tot, dict(t_w=t_w, t_coll_ser=t_coll, t_coll_eff=(1-h)*t_coll,
                     launch=p['launch_ms'], t_attn=t_attn)


def decode_rate(p, m, L, C=1, h=0.8, O=None):
    O = O or {}
    t, d = t_step(p, m, L, C, h, O)
    r_bw = C/(t/1000.0)
    ceiling = p['dec_peak']*O.get('eff_dec_'+p.get('tag', ''), p['eff_dec'])*1e12/(2*m['pa'])
    return min(r_bw, ceiling), t, d, ceiling


# ---------- prefill ----------
def prefill(p, m, eff, chunk=CHUNK, fabric=False, O=None):
    O = O or {}
    t_comp = 2*m['pa']*chunk/(p['prefill_peak']*eff*1e12)
    t_coll = N_COLL*p['coll_us']/1e6
    t_launch = p['launch_ms']/1000.0
    vol = 2*61*chunk*HID*1/1e9                       # GB/chunk of TP activation traffic (FP8 acts)
    t_fab = vol/O.get('fabric_'+p.get('tag', ''), p['fabric_gbs']) if fabric else 0.0
    tot = t_comp+t_coll+t_launch+t_fab
    return chunk/tot, dict(t_comp=t_comp*1e3, t_coll=t_coll*1e3,
                           t_launch=t_launch*1e3, t_fab=t_fab*1e3, vol=vol)


# ---------- economics ----------
def annual(p, H, O=None):
    O = O or {}
    cap = capex_annual(p, O)
    pw = O.get('elec', ELEC)*(p['p_load']*H + p['p_idle']*(H_FULL-H))
    return cap, pw, cap+pw


def per_M(p, R, H, O=None):
    cap, pw, tot = annual(p, H, O)
    tok = R*3600*H
    return tot/tok*1e6


def breakeven_hours(pA, RA, pB, RB, O=None):
    O = O or {}
    elec = O.get('elec', ELEC)
    kA = capex_annual(pA, O)+elec*pA['p_idle']*H_FULL; gA = elec*(pA['p_load']-pA['p_idle'])
    kB = capex_annual(pB, O)+elec*pB['p_idle']*H_FULL; gB = elec*(pB['p_load']-pB['p_idle'])
    den = gA*RB-gB*RA
    return float('inf') if abs(den) < 1e-12 else (kB*RA-kA*RB)/den


def plat(O=None):
    O=O or {}
    out={}
    for k0,p in P.items():
        q=dict(p)
        for f in ('capex','bw','coll_us','launch_ms','p_load','p_idle','resale','fabric_gbs','eff_dec','dec_peak','prefill_peak'):
            kk=f+"_"+k0
            if kk in O: q[f]=O[kk]
        if 'elec' in O: pass
        out[k0]=q
    return out['A'], out['B']

def perM_win(pA,rA,pB,rB,H,O=None):
    a=per_M(pA,rA,H,O); b=per_M(pB,rB,H,O)
    return a,b,('A' if a<b else 'B')

def crossings(pA,pB,m,H,O=None,h=0.8,rng=64.0):
    out=[]; prev=None; C=1.0
    while C<=rng:
        rA=decode_rate(pA,m,8192,C,h,O)[0]; rB=decode_rate(pB,m,8192,C,h,O)[0]
        a,b,w=perM_win(pA,rA,pB,rB,H,O)
        if prev and prev[1]!=w: out.append((round(prev[0],2),round(C,2),prev[1],w))
        prev=(C,w); C+=0.25
    return out

if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='cap':
        W=298.1; E=188.8*2**30/1e9
        print(f"DeepSeek resident {W} GB, Engram {E:.0f} GB")
        for k,p in P.items():
            free=p['mem_gb']-W
            eng = free>=E+10
            kv = free-(E if eng else 0)
            print(f"  {k}: usable {p['mem_gb']:.0f} GB; free after weights {free:.0f} GB;"
                  f" Engram resident: {'yes' if eng else 'NO (stream from SSD)'};"
                  f" KV left {kv:.0f} GB = {kv*1e9/(0.87*1024)/1e6:.0f}M tokens")
        raise SystemExit

    print("### 6b. winner and $/1M by duty cycle (h=0.8)")
    for mn,m in MODELS.items():
        for C in (1,4,8,32):
            pA,pB=plat()
            rA=decode_rate(pA,m,8192,C,0.8)[0]; rB=decode_rate(pB,m,8192,C,0.8)[0]
            line=[]
            for H in (365,1460,4380,8760):
                a,b,w=perM_win(pA,rA,pB,rB,H)
                line.append(f"{H/365:.0f}h/d {w}({a:.2f}/{b:.2f})")
            print(f"  {mn:20s} C={C:2d}  "+" | ".join(line))

    print("\n### 7b. crossover concurrency C* where $/1M equal")
    for mn,m in MODELS.items():
        for h in (0.5,0.8,1.0):
            pA,pB=plat()
            print(f"  {mn:20s} h={h:.1f} 4h/d "+str(crossings(pA,pB,m,1460,h=h))+f"   24/7 "+str(crossings(pA,pB,m,8760,h=h)))
    for mn,m in MODELS.items():
        for eff in (0.026,0.15):
            pA,pB=plat({'eff_dec_A':eff})
            print(f"  {mn:20s} effA={eff:.3f} 24/7 "+str(crossings(pA,pB,m,8760)) )

    print("\n### 9. SENSITIVITY on $/1M (h=0.8)")
    def show(label,O=None,h=0.8,C=8,mod='DeepSeek-V4.1-Flash'):
        pA,pB=plat(O)
        mm=MODELS[mod]
        rA=decode_rate(pA,mm,8192,C,h,O)[0]; rB=decode_rate(pB,mm,8192,C,h,O)[0]
        a4=per_M(pA,rA,1460,O); b4=per_M(pB,rB,1460,O)
        a24=per_M(pA,rA,8760,O); b24=per_M(pB,rB,8760,O)
        print(f"  {label:48s} R_A={rA:6.0f} R_B={rB:6.0f} | 4h {a4:5.2f}/{b4:5.2f} {'A' if a4<b4 else 'B'}"
              f" | 24/7 {a24:5.2f}/{b24:5.2f} {'A' if a24<b24 else 'B'}")
    for C in (1,8,32):
        print(f"  -- C={C} --")
        show("reference",C=C)
        for h in (0.0,0.5,1.0): show(f"h={h:.1f}",h=h,C=C)
        show("B coll 80us (host-bounce PCIe)",{'coll_us_B':80},C=C)
        show("B coll 40us",{'coll_us_B':40},C=C)
        show("A eff_dec 2.6% (M=1 GEMV)",{'eff_dec_A':0.026},C=C)
        show("A eff_dec 15% (int8 at M=32)",{'eff_dec_A':0.15},C=C)
        show("A launch 1.5 ms (Metal encoding)",{'launch_ms_A':1.5},C=C)
        show("electricity $0.15",{'elec':0.15},C=C)
        show("electricity $0.45",{'elec':0.45},C=C)
        show("B load 3.3 kW",{'p_load_B':3.3},C=C)
        show("A capex 48k",{'capex_A':48000},C=C)
        show("B capex 80k",{'capex_B':80000},C=C)
        show("both resale 0%",{'resale_A':0.0,'resale_B':0.0},C=C)
        show("DS active 13.4 GB (80% eff reading)",{'act_DS':'x'},C=C) if False else None
    print("\n### 9b. DeepSeek active-bytes sensitivity (17 -> 13.4 GB), C=1 and C=8")
    for k,p in P.items():
        for ag in (13.4,17.0):
            q=dict(p); mm=dict(MODELS['DeepSeek-V4.1-Flash']); mm['active_gb']=ag
            r=decode_rate(q,mm,8192,1,0.8)[0]
            r8=decode_rate(q,mm,8192,8,0.8)[0]
            print(f"  {k} active={ag:5.1f} GB  C1={r:6.1f} tok/s  C8={r8:6.1f}")
    print("\n### 9c. prefill sensitivity")
    for k,p in P.items():
        for eff in (0.15,0.25,0.40,0.10,0.05):
            r0,_=prefill(p,MODELS['DeepSeek-V4.1-Flash'],eff)
            r1,_=prefill(p,MODELS['DeepSeek-V4.1-Flash'],eff,fabric=True)
            print(f"  {k} eff={eff:.2f}  roofline {r0:7.0f}  +fabric {r1:7.0f} tok/s")
