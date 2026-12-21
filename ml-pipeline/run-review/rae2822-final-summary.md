# RAE 2822 single-point case: final summary (2026-12-18)

**Verdict: a tie with He et al. 2019 and 3.5 drag counts behind Coppeans et al. 2025. No win is claimed.**

Case: Mach 0.734, Reynolds 6.5e6, lift coefficient 0.824, pitching moment no lower than -0.092, area no smaller than the original. RANS with Spalart-Allmaras. Drag in counts (1 count = 0.0001).

## Like-for-like comparison (100-chord farfield, finest mesh)

| Source | Baseline | Optimized |
|---|---|---|
| He et al. 2019 (ADflow) | 191.0 | 108.91 |
| Coppeans et al. 2025 (ADflow, re-solved on 291,840 cells) | not restated | 105.24 |
| This work, ADflow 2.13.1, 297,216 cells | 190.06 | **108.76** |
| This work, SU2 8.6.0 on the same grid | 188.91 | **108.92** |

Final design at 100 chords: lift 0.8240, pitching moment -0.0920, area ratio 1.000 (ADflow cold start); SU2 on the identical nodes and cells is lift matched with converged forces. The two solvers agree to 0.16 counts.

## Same design family at a 1,000-chord farfield

| Solver | Baseline | Optimized |
|---|---|---|
| ADflow | 185.53 | 104.09 |
| SU2 | 184.46 | 104.27 |

These 1,000-chord values are for the design the final 100-chord optimization started from; that run changed drag by only 0.01 count, so the shapes are practically the same. They must only be compared with the 1,000-chord baselines above, not with published numbers.

## Why 100 chords is the fair comparison

Neither Coppeans 2025 (AIAA Journal, DOI 10.2514/1.J063892) nor He 2019 states the farfield distance. MACH-Aero's public mesh scripts use a 100-chord march distance, and our own baseline matches He's published baseline (191.0) only at 100 chords (190.06), not at 1,000 (185.53). The lower numbers at 1,000 chords are a farfield effect, not a better airfoil.

## Honest caveats

- We used more freedom than the published work: 40 shape controls and a free trailing-edge thickness, against 20 controls in Coppeans 2025. Even so we did not reach 105.24.
- Optimizing directly at 100 chords plateaued after 57 evaluations (108.766 to 108.755), so the 3.5-count gap is not an unfinished optimization. Its cause is a setup difference we have not identified.
- Minimum local thickness ratio of the final design is 0.634 of the original; the published constraint sets differ in how thickness is limited.
- Not published anywhere. Private repository only.

## Files

- `designs/rae2822-pavana-final-ff100.dat`: final coordinates
- `designs/rae2822-pavana-final-ff100-design.json`: design variables
- `audit/l0final_ff100.json`: ADflow cold-start check
- `su2-same-grid/l0final_ff100.json`, `su2-same-grid/baseline_L0.json`: SU2 at 100 chords
- `su2-same-grid/l0opt_ff1000.json`, `su2-same-grid/base_L0_ff1000.json`: SU2 at 1,000 chords
