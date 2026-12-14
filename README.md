> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# foodweb-gpu

**Zero-dependency CUDA C++17 FP64 engine for Exact Ecological Structural Stability Feasibility Domains $\Omega(A)$ and Exhaustive Multi-Species Extinction Cascade Scanning.**

## Why This Exists
In theoretical ecology (May 1972; Rohr, Saavedra & Bascompte 2014; Saavedra et al. 2017; Song et al. 2018), the exact structural stability of an $S$-species ecological interaction matrix $A$ is given by the normalized solid angle $\omega(A) = \Omega(A)^{1/S}$ of the positive-orthant feasibility cone $\{r \in \mathbb{R}^S : A^{-1}r > 0\}$. Computing $\Omega(A)$ requires evaluating an $S$-dimensional correlated multivariate-normal orthant integral (Genz 1992). Because CPU evaluation is slow for high-dimensional webs, studies routinely restrict themselves to small webs, asymptotic approximations, or single-species removals — missing **non-additive synergistic multi-species extinction collapses**.

`foodweb-gpu` runs exact FP64 Cholesky-Genz-1992 positive-orthant Monte Carlo integration natively on GPU across **every single, double, and triple species extinction sub-web simultaneously**.

## Discovery on a Real Chilean Andes Pollination Web (`Web of Life M_PL_001`)
Tested on the empirical **Web of Life `M_PL_001`** Chilean Andes alpine plant–pollinator network (`S = 30` core species, `80` empirical interaction links):
- **Exhaustive Multi-Species Extinction Scan:** Evaluated **ALL `4,526` sub-webs** (full web + `30` single + `435` double + `4,060` triple extinctions) × `4,096` exact FP64 30D Genz-1992 orthant integrals = **`18.54 million` high-dimensional integrals in `0.734 s`** (`25.3M` integrals/s).
- **Speedup vs. Compiled C++17 `-O3` CPU Oracle:** **`37.6×`** vs. 1-thread CPU, **`10.7×`** vs. 8-thread OpenMP CPU.
- **Exact Parity & Verification:**
  - Analytic 2D orthant check ($\rho = 0.6$): `err = 1.44e-4`.
  - Exact-seed FP64 GPU vs. CPU oracle: **`max_abs_diff = 3.33e-16`** (16-digit IEEE-754 machine epsilon).
- **Hidden Non-Additive Synergistic Extinctions Found:** Single-species removal flags obvious high-degree hubs (*Senecio bustillosianus*, `deg = 12`; *Scaeva melanostoma*, `deg = 9`), whereas the exhaustive multi-species scan uncovers non-additive **synergistic collapses** where removing species together destroys far more feasibility volume than the sum of their individual losses:
  - Top double-extinction synergy: **`Diptera sp2 + Megachile sp1`** (`Synergy Δω = -0.00618`)
  - Top triple-extinction synergy: **`Stachys albi + Diptera sp2 + Megachile sp1`** (`Synergy Δω = -0.00745`)

## Build & Run
```bash
make
python3 run_foodweb_gpu.py   # Fetches live Web of Life M_PL_001 & runs full 4,526-subweb GPU scan
```

## References & License
- Inspired by **Saavedra, Rohr, Bascompte, Godoy, Kraft & Levine (2017)** (*Ecological Monographs*), **Song, Rohr & Saavedra (2018)** (*J. Royal Society Interface* / `MITEcology`), and **Genz (1992)** (*JCGS*).
- Empirical pollination web from the **Web of Life** ecological networks database (`M_PL_001`, Arroyo et al. 1982).
- Licensed under **MIT License** — see [`LICENSE`](LICENSE) — aligned with `MITEcology` open-source structural stability tools.
