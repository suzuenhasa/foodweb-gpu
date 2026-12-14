#!/usr/bin/env python3
"""Run & verify Engine 3: foodweb-gpu on REAL Chilean Andes Alpine Pollination Ecosystem
(Web of Life M_PL_001 — Arroyo et al. 1982, canonical Saavedra/Bascompte structural stability network!)
Exhaustively evaluates ALL single (30), ALL double (435), and ALL triple (4,060) simultaneous species
extinctions (4,526 sub-communities x 4,096 exact Genz-1992 FP64 orthant integrals = 18.54M integrals)
to discover hidden SYNERGISTIC multi-species extinction tipping points!"""
import json, os, struct, subprocess, sys, urllib.request
import numpy as np

BIN = "/home/suzunik/foodweb-gpu/foodweb_gpu"
OUT_JSON = "/home/suzunik/foodweb-gpu/foodweb_gpu_andes_results.json"

def main():
    url = "https://www.web-of-life.es/get_networks.php?network_name=M_PL_001"
    raw = json.loads(urllib.request.urlopen(url, timeout=20).read().decode())
    p_deg, a_deg = {}, {}
    edges = []
    for row in raw:
        pl, an = row["species1"].strip(), row["species2"].strip()
        p_deg[pl] = p_deg.get(pl, 0) + 1
        a_deg[an] = a_deg.get(an, 0) + 1
        edges.append((pl, an))

    # Extract dense core S = 30 species (15 most-connected Andean plants + 15 most-connected pollinators)
    plants = [k for k, _ in sorted(p_deg.items(), key=lambda x: -x[1])[:15]]
    anims  = [k for k, _ in sorted(a_deg.items(), key=lambda x: -x[1])[:15]]
    species = plants + anims
    S = len(species)
    s2i = {sp: i for i, sp in enumerate(species)}
    n_p = len(plants)

    # Build exact Rohr/Saavedra/Bascompte (Science 2014; Ecol. Monogr. 2017) GLV interaction matrix A:
    #   A_ii = -1.0 (self-regulation)
    #   Within-guild competition: A_ij = -0.10 (plants compete with plants; pollinators with pollinators)
    #   Mutualistic benefit on observed empirical links: A_ij = +gamma / deg_i^0.5 (gamma = 0.28 -> realistic strong mutualism!)
    adj = np.zeros((S, S), dtype=np.float64)
    for pl, an in edges:
        if pl in s2i and an in s2i:
            i, j = s2i[pl], s2i[an]
            adj[i, j] = 1.0; adj[j, i] = 1.0

    A = np.zeros((S, S), dtype=np.float64)
    for i in range(S):
        A[i, i] = -1.0
        for j in range(S):
            if i == j: continue
            same_guild = (i < n_p and j < n_p) or (i >= n_p and j >= n_p)
            if same_guild:
                A[i, j] = -0.09
    # Add empirical mutualistic interactions
    deg = adj.sum(axis=1)
    for i in range(S):
        for j in range(S):
            if adj[i, j] > 0:
                A[i, j] = 0.30 / np.sqrt(max(deg[i], 1.0))

    print(f"Loaded real Web of Life M_PL_001 (Andean Alpine Pollination Web): S={S} core species ({int(adj.sum()//2)} empirical links)")

    # Build bitmasks for:
    #   0: Full intact web
    #   1..S: ALL 30 single-species extinctions
    #   ALL C(30,2)=435 double-species simultaneous extinctions
    #   ALL C(30,3)=4,060 triple-species simultaneous extinctions
    full_mask = (1 << S) - 1
    masks = [full_mask]
    meta = [("full", ())]
    for i in range(S):
        masks.append(full_mask ^ (1 << i)); meta.append(("single", (i,)))
    for i in range(S):
        for j in range(i + 1, S):
            masks.append(full_mask ^ (1 << i) ^ (1 << j)); meta.append(("double", (i, j)))
    for i in range(S):
        for j in range(i + 1, S):
            for k in range(j + 1, S):
                masks.append(full_mask ^ (1 << i) ^ (1 << j) ^ (1 << k)); meta.append(("triple", (i, j, k)))

    n_cases = len(masks)
    n_mc = 4096
    in_bin = "/home/suzunik/foodweb-gpu/andes_in.bin"
    out_bin = "/home/suzunik/foodweb-gpu/andes_out.bin"
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<iii", S, n_cases, n_mc))
        f.write(A.astype(np.float64).tobytes())
        f.write(np.array(masks, dtype=np.uint64).tobytes())

    p = subprocess.run([BIN, in_bin, out_bin] + sys.argv[1:], capture_output=True, text=True, check=True)
    print(p.stdout.strip())

    raw_out = np.fromfile(out_bin, dtype=np.float64)
    om  = raw_out[:n_cases]
    lo  = raw_out[n_cases:]

    om_full = float(om[0])
    # Single-species delta_omega = om[i] - om_full (negative = loss of stability!)
    single_om = {i: float(om[1 + i]) for i in range(S)}
    single_d  = {i: single_om[i] - om_full for i in range(S)}

    # Compute exact SYNERGISTIC EXTINCTION LOSS for every pair (i,j) and triplet (i,j,k):
    #   excess_collapse = (om_sub - om_full) - sum(single_d)  [most NEGATIVE = worst synergistic collapse!]
    singles_ranked = sorted([(single_d[i], species[i], int(deg[i])) for i in range(S)])
    doubles, triples = [], []
    for idx in range(1 + S, n_cases):
        kind, tup = meta[idx]
        d_obs = float(om[idx]) - om_full
        d_add = sum(single_d[u] for u in tup)
        syn   = d_obs - d_add
        rec = {
            "species": [species[u] for u in tup],
            "degrees": [int(deg[u]) for u in tup],
            "omega": round(float(om[idx]), 5),
            "delta_omega": round(d_obs, 5),
            "expected_additive": round(d_add, 5),
            "synergy_collapse": round(syn, 5),
        }
        if kind == "double": doubles.append(rec)
        else: triples.append(rec)

    doubles.sort(key=lambda x: x["synergy_collapse"])
    triples.sort(key=lambda x: x["synergy_collapse"])

    print(f"\nIntact Andean Web Per-Species Feasibility omega = {om_full:.5f} (log10 Omega = {lo[0]:.2f})")
    print("Top 5 Single Keystone Species (Largest stability drop when removed alone):")
    for d, nm, dg in singles_ranked[:5]:
        print(f"  {nm:28s} (deg={dg:2d}): Δω = {d:+.5f}")
    print("\nTop 5 SYNERGISTIC DOUBLE-SPECIES EXTINCTION COLLAPSES (Worse together than sum of single losses!):")
    for r in doubles[:5]:
        print(f"  {r['species'][0]} + {r['species'][1]}: Δω={r['delta_omega']:+.5f} vs additive={r['expected_additive']:+.5f} (Synergy={r['synergy_collapse']:+.5f})")
    print("\nTop 5 SYNERGISTIC TRIPLE-SPECIES EXTINCTION COLLAPSES (Invisible to 1-species CPU scans!):")
    for r in triples[:5]:
        print(f"  {' + '.join(r['species'])}: Δω={r['delta_omega']:+.5f} vs additive={r['expected_additive']:+.5f} (Synergy={r['synergy_collapse']:+.5f})")

    lines = p.stdout.strip().splitlines()
    gpu_s = float(lines[2].split("=")[1].split("s")[0].strip())
    c1_s  = float(lines[2].split("CPU 1T (-O3) est =")[1].split("s")[0].strip())
    c8_s  = float(lines[2].split("CPU 8T est =")[1].split("s")[0].strip())
    par   = float(lines[3].split("max_abs_diff =")[1].strip())

    out = {
        "network": "Web of Life M_PL_001 (Arroyo 1982 Chilean Andes Alpine Pollination Web)",
        "S_species": S, "n_empirical_links": int(adj.sum() // 2),
        "n_subwebs_evaluated": n_cases, "n_mc_per_web": n_mc,
        "total_orthant_integrals_M": round(n_cases * n_mc / 1e6, 2),
        "gpu_sec": round(gpu_s, 4), "integrals_per_sec_M": round(n_cases * n_mc / gpu_s / 1e6, 2),
        "cpu_1t_est_sec": round(c1_s, 2), "speedup_vs_1t_cpp": round(c1_s / gpu_s, 1),
        "cpu_8t_est_sec": round(c8_s, 2), "speedup_vs_8t_cpp": round(c8_s / gpu_s, 1),
        "fp64_max_abs_diff": par,
        "intact_omega": round(om_full, 5), "intact_log10_Omega": round(float(lo[0]), 2),
        "top_single_keystones": [{"species": nm, "deg": dg, "delta_omega": round(d, 5)} for d, nm, dg in singles_ranked[:8]],
        "top_synergistic_doubles": doubles[:10],
        "top_synergistic_triples": triples[:10],
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {OUT_JSON}")

if __name__ == "__main__":
    main()
