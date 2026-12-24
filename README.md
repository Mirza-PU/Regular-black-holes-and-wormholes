# Physics-Informed Neural Networks for Regular Black Holes and Wormholes in Mixed Scalar-$f(R)$ Gravity

PyTorch implementation for the paper *"Physics-informed neural networks for regular black holes and wormholes in mixed scalar-$f(R)$ gravity: verification and ansatz-free reconstruction"* (submitted to *Physics of the Dark Universe*).

This repository verifies the horizon-crossing solutions of García-Cutillas, Contreras, and Bargueño (2026) [`arXiv:2612.31327v1`] and extends them in two directions:
1. **Ansatz-free dual-network inverse discovery (Ext. 1):** Learns both $\hat{\phi}(r)$ and $\hat{V}(r)$ directly from the full kinematic constraint without assuming the numerator ansatz $N_i(r)=C_i P_i(r)$.
2. **Two-sided Simpson-Visser reconstruction (Ext. 2):** Extends the solution smoothly across the bounce throat $r=0$ on $r\in[-20,20]$ for black-bounce ($a=0.9$), one-way wormhole ($a=2.0$), and traversable wormhole ($a=2.5$) regimes.

## Key Features
- Log-space residual scaling for multi-decade radial domains ($r \in [10^{-3}, 10^3]$).
- Symmetric coordinate mapping ($x = \operatorname{arsinh}(r)$) for two-sided wormhole geometries.
- Hard boundary-condition ansatzes enforcing $\hat{\phi}(r_{\max}) = 1$ and $\hat{V}(r_{\max}) = 0$.
- Two-stage optimization (Adam + L-BFGS) with a 5-seed statistical audit (`seeds = [42, 43, 44, 45, 46]`).

## Five-Seed Audit Summary

| Case | Metric | Max (median [IQR]) | Median (median [IQR]) | $\max\phi$ (mean ± std) |
| :--- | :---: | :---: | :---: | :---: |
| Verify Hayward ($m/m_*=1.0$) | `rel_err` | $3.37\times 10^{-3}$ [$3.16\times 10^{-4}$] | $2.08\times 10^{-3}$ [$1.87\times 10^{-4}$] | $1.6422 \pm 0.0011$ |
| Verify SV ($a=0.9$) | `rel_err` | $2.90\times 10^{-4}$ [$1.50\times 10^{-4}$] | $8.30\times 10^{-5}$ [$7.70\times 10^{-5}$] | $2.7436 \pm 0.0013$ |
| Ext1 Hayward Dual-PINN | $\|X\|$ | $9.01\times 10^{-3}$ [$3.90\times 10^{-3}$] | $2.26\times 10^{-3}$ [$1.11\times 10^{-3}$] | $1.5500 \pm 0.000023$ |
| Ext2 SV Black-bounce ($a=0.9$) | $\|X\|$ | $4.31\times 10^{-3}$ [$1.80\times 10^{-3}$] | $1.20\times 10^{-3}$ [$5.32\times 10^{-4}$] | $1.5000 \pm 0.000007$ |
| Ext2 SV One-way WH ($a=2.0$) | $\|X\|$ | $2.84\times 10^{-3}$ [$9.63\times 10^{-4}$] | $1.29\times 10^{-3}$ [$4.80\times 10^{-4}$] | $1.4501 \pm 0.000068$ |
| Ext2 SV Traversable WH ($a=2.5$) | $\|X\|$ | $2.69\times 10^{-3}$ [$5.10\times 10^{-4}$] | $1.10\times 10^{-3}$ [$3.08\times 10^{-4}$] | $1.4002 \pm 0.000122$ |

## Generated Figures
All outputs are saved to `mixed_scalar_fR_paper_outputs/`:
- `fig1_hayward_verification_vs_ext1.png` — Hayward $\phi(r)$ and $V(r)$ comparing the analytical ODE reference, 5-seed verification PINN, and Ext. 1 Dual-PINN.
- `fig2_sv_verification_and_twosided.png` — Simpson-Visser verification ($a=0.9$) and two-sided $\hat{\phi}(r), \hat{V}(r)$ across $r=0$ for $a \in \{0.9, 2.0, 2.5\}$.
- `fig3_residuals_and_convergence.png` — Pointwise kinematic residual $|X(r)|$ and Adam convergence curves (median and IQR over 5 seeds).
- `fig4_multiseed_audit_bars.png` — Five-seed boxplots of $\max|X(r)|$ and median $|X(r)|$.

## Requirements & Usage
```bash
pip install torch numpy scipy pandas matplotlib
python run_multiseed_pinn.py
