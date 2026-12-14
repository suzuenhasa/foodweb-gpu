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
- **Exhaustive Multi-Species Extinction Scan (`--precision fp64` vs `--precision hilo`):**
  - **`--precision fp64` (default):** Evaluated **ALL `4,526` sub-webs** × `4,096` exact 30D Genz-1992 integrals = **`18.54M` integrals in `0.753 s`** (`24.6M/s`, **`39.0×`** vs 1T / **`12.0×`** vs 8T OMP, exact-seed parity **`3.33e-16`**).
  - **`--precision hilo` (0 `.f64` PTX ops, Cody-1969 `ds_erfc` + Acklam `ds_norm_inv`):** **`0.527 s`** (`35.2M/s`, **`1.43×` faster than FP64**, **`62.7×`** vs 1T / **`17.2×`** vs 8T OMP, exact-seed parity **`3.54e-09`**).
- **Exact Analytic 2D Verification ($\rho = 0.6$):** `err = 1.44e-4`.
- **Hidden Non-Additive Synergistic Extinctions Found:** Single-species removal flags obvious high-degree hubs (*Senecio bustillosianus*, `deg = 12`; *Scaeva melanostoma*, `deg = 9`), whereas the exhaustive multi-species scan uncovers non-additive **synergistic collapses** where removing species together destroys far more feasibility volume than the sum of their individual losses:
  - Top double-extinction synergy: **`Diptera sp2 + Megachile sp1`** (`Synergy Δω = -0.00618`)
  - Top triple-extinction synergy: **`Stachys albi + Diptera sp2 + Megachile sp1`** (`Synergy Δω = -0.00745`)

## Build & Run
```bash
make
python3 run_foodweb_gpu.py                       # Fetches live Web of Life M_PL_001 & runs full 4,526-subweb scan
./foodweb_gpu andes_in.bin out.bin --precision hilo  # FP32 Hi-Lo Double-Single (0 .f64 ops, ~1.43x faster on RTX!)
```

## References & License
- Inspired by **Saavedra, Rohr, Bascompte, Godoy, Kraft & Levine (2017)** (*Ecological Monographs*), **Song, Rohr & Saavedra (2018)** (*J. Royal Society Interface* / `MITEcology`), and **Genz (1992)** (*JCGS*).
- Empirical pollination web from the **Web of Life** ecological networks database (`M_PL_001`, Arroyo et al. 1982).
- Licensed under **MIT License** — see [`LICENSE`](LICENSE) — aligned with `MITEcology` open-source structural stability tools.
