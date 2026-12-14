import glob
import json

adds = {
    "S313": ('> "scale = at_zero ? scale : edge / q0;" — mlx/backend/metal/kernels/quantized.h:2966', "scale = at_zero"),
    "S315": ('> "threadgroup half* dst;" — mlx/backend/metal/kernels/fp_quantized.h:292', "threadgroup half* dst"),
    "S316": ('> "is not supported. The supported bits are 1, 2, 3, 4, 5, 6 and 8." — mlx/ops.cpp:5221', "supported bits are 1, 2, 3"),
    "S318": ('> "quant_params = {"group_size": group_size, "bits": bits, "mode": mode}" — mlx-lm utils.py:1048 (scratch copy)', "quant_params = {"),
    "S337": ('> "A GGUF runs only on an external engine: it never loads in oMLX\'s MLX engines" — docs/Splash.md:38', "runs only on an external engine"),
    "S342": ('> "| 32 | 620.9 (1.96 / 2.17) | **628.0** (1.55 / 1.75) | 179.4 (12.1 / 29.5) | 44.5 (282 / 307), 0 cached |" — results/omlx074-2026-11-04/README.md:30', "620.9 (1.96 / 2.17)"),
    "S361": ('> "| Mac mini M5 Pro | server first token, 4k / 16k prompt | 9.3 / 39.7 s | **5.9 / 25.7 s** |" — docs/RESULTS.md:1133', "9.3 / 39.7 s"),
    "S362": ('> "| QMM_BAND=<RB> | MLX qmm grid remapped into row-block bands (function constant 41) | 1,065-token prefill 963 -> 961/959/962 tok/s (RB 4/8/16); 8k at 512-row chunks 858 -> 849/827 (drifting) | off" — docs/research/mlxfast-1780.md:114', "QMM_BAND=<RB>"),
    "S367": ('> "so its total flattens at ~265–390 tok/s while worst TTFT grows to 17–49 s" — docs/RESULTS.md:356', "flattens at ~265"),
}

for sid, (line, probe) in adds.items():
    p = f"sources/{sid}.md"
    t = open(p).read()
    if probe in t:
        print(sid, "already")
        continue
    if "## What it does not show" in t:
        t = t.replace("## What it does not show", line + "\n\n## What it does not show", 1)
    else:
        t = t.rstrip() + "\n\n## Excerpts\n" + line + "\n"
    open(p, "w").write(t)
    print("added to", sid)

fix = {
    "Q11-04": "| tok/s | 122 / 114 | 159 / 160 | 181 / 184 | 201 / 208 | **212 / 218** | 205 / 207 | 197 / 202 | 190 / 196 | 187 / 194 |",
    "Q11-08": "| QMM_BAND=<RB> | MLX qmm grid remapped into row-block bands (function constant 41) |",
}
for f in glob.glob("fragments/*.claims.jsonl"):
    rows = []
    for line in open(f):
        if not line.strip():
            continue
        d = json.loads(line)
        if d["id"] in fix:
            d["quote"] = fix[d["id"]]
        rows.append(d)
    with open(f, "w") as out:
        for d in rows:
            out.write(json.dumps(d, ensure_ascii=False) + "\n")
print("trimmed")
