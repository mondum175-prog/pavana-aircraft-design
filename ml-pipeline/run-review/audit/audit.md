# Audit: our RAE 2822 (ADODG case 2) setup against Michigan's

Status: in progress, updated 2026-12-16 05:00 UTC. Sources read directly:
- C25: Coppeans, Fidkowski, Martins, AIAA J 2025, doi 10.2514/1.J063892 (Tables 5, 6, 8)
- H19: He, Li, Mader, Yildirim, Martins, AST 87 (2019) 48-61, author preprint (Tables 4, 5, 6)

## Drag, counts

| Source | Cells | Baseline | Optimized |
|---|---|---|---|
| C25, ADflow O-mesh, 20 FFD points | 18,240 | not stated | 111.00 |
| C25, ADflow O-mesh, 20 FFD points | 72,960 | not stated | 105.86 |
| C25, the 72,960-cell design re-solved | 291,840 | not stated | 105.24 (xflow 104.51) |
| H19, O-mesh, 40 variables | 32,768 | 198.41 | 109.89 |
| H19, O-mesh, 40 variables | 131,072 | 194.40 | 108.91 |
| H19, C-mesh, finest | 2,240,000 | 191.00 | 109.51 |
| Ours, O-mesh, 21 variables | 18,576 | 196.50 | 119.25 |
| Ours, O-mesh, 21 variables | 74,304 | 191.90 | 112.09 |
| Ours, O-mesh, 21 variables (6.7 orders converged) | 297,216 | 190.06 | 110.53 |

H19 does NOT report 105.9; that figure is C25 only. Against H19 our finest result is 1.6 counts higher; against C25 about 5.

## Differences

Effects marked "multiplier" are first-order estimates from the Lagrange multipliers of our converged L1 run, not re-optimizations.

| Item | Michigan | Ours | Effect on drag |
|---|---|---|---|
| Trailing-edge thickness during optimization | free (paired points move oppositely) | locked | rae2822_te_free: 112.17 to 111.58, flat after 68 gradients, so about 0.6 count |
| Trailing edge in the ADflow mesh | not stated in C25; xflow mesh is sharp | sharp edge opened to 0.1% chord | rae2822_te_sharp: about 110.3 to 110.35 when interrupted (loose 1e-6 flow target, noise 0.05); not yet re-solved independently |
| Area floor | baseline area | 1.00014 x baseline | about 0.01 count (multiplier, corrected) |
| Area baseline | original airfoil | opened airfoil, slightly larger | about 0.07 count per 0.1% area (multiplier, corrected) |
| Cm floor | -0.092 | -0.092, quarter chord, nose-up positive | same on L1; on L0 our design sits at -0.0894, so unused margin worth about 0.1 count (multiplier, corrected) |
| Cm reference point | not stated in what I read | quarter chord | 0.04 count per 0.001 Cm (multiplier, corrected) |
| Shape variables | C25: 10 chordwise stations, 20 points; H19: up to 40 on the O-mesh | 12 stations, 24 points, 21 variables | H19: 20 to 40 variables gained 1.16 counts |
| FFD box | H19: 1% chord off the surface, uniform (stated for its NACA 0012 case) | 2% margin | not measured |
| Thickness limits | C25: text says 10%, its table says 30%; never active | 15% of baseline, not active | none |
| Cell counts | 72,960 / 291,840 | 74,304 / 297,216 | not the cause, sizes match |
| Farfield | NOT STATED in C25 (full text searched) or in the RAE 2822 pages of H19 that were read; H19 uses 150 chords for NACA 0012 | 100 chords | LARGE: 100 to 1000 chords takes 4.3 counts off our optimum on 74,304 cells, see below. Whether it is a mismatch is unknown |
| Turbulence model options | not stated in what I read | SA without ft2, vorticity, freestream 0.21 | 0.06 count or less on our optimum |
| Temperature | not stated | 288.15 K | 300 K: -0.02 |
| Optimizer | SNOPT; H19 tolerance 1e-6 | SLSQP, scaled KKT residual 6% of the gradient norm | unknown; our run was flat at the end |

## One-at-a-time solves on 74,304 cells

Drag in counts, fixed shape, lift matched at 0.824. "ref" is our setup. JSON files are in this folder.

| Change | Baseline | Our optimum |
|---|---|---|
| ref | 191.90 | 112.09 |
| freestream eddy viscosity ratio 0.009 | 191.84 | 112.03 |
| ADflow default SA (ft2, strain, 0.009) | 191.85 | 112.04 |
| second-order turbulence advection | 191.59 | 112.04 |
| 300 K | 191.88 | 112.07 |
| farfield 20 chords | 211.68 | 132.32 |
| farfield 300 chords | 188.78 | 108.79 |
| farfield 1000 chords | 187.91 | 107.76 |

## Run notes
- rae2822_te_sharp and rae2822_te_free are two different runs (--te-open 0 and 0.001), not a double launch.
- The first sharp-edge run was stuck: its first flow solve stalled near 2.8e-8 density residual (forces steady at CL 0.8243, 113.1 counts, Cm -0.0975) and never reached its 1e-10 target. Stopped and restarted at 01:55 UTC with a 1e-6 target.
- All runs stopped at 03:07 UTC on 12/16. Not a reboot or a solver failure: the Claude desktop app updated itself and Windows closed every process started from it, WSL included, and the watchdog with them. They now start through WMI, outside the app, and the ADflow queue (cases/queue.sh, resumable) is under the watchdog.
- rae2822_te_free was not restarted: its last 30 steps gained 0.005 count.
- rae2822_te_sharp resumes from its last saved design as rae2822_te_sharp2 with a 1e-8 flow target.
- Comparing drag at different farfield distances is only like for like when both are stated. Report our number at 100 and 1000 chords, and do not claim a win over C25 on the strength of the farfield change alone.

## Update 2026-12-16 11:10 UTC

- The job audit/opt_te_sharp_L1 was not stalled, it had crashed at 04:57 UTC. Re-meshing the optimized sharp shape from scratch gives bad cells at its very thin trailing edge, ADflow raised an error on one rank and the others hung. A design with a sharp edge is now scored on the optimizer's own grid, deformed from the baseline grid. So these scores are not from an independent mesh.
- queue.sh now has a wall-time limit and at most two tries per job; queue.log and log tails are copied to this folder.
- Sharp-edge optimum on 73,728 cells, 100 chords, 1e-8 residual target: 110.34 counts, Cm -0.09200, area 1.00014 (same as with the 1e-6 target).
- Farfield 150 chords: baseline 190.29, opened-edge optimum 110.42 (74,304 cells).
- SU2 on the same deformed grids: running, results in run-review/su2-same-grid/.

## Update 2026-12-17 01:45 UTC: finest mesh (294,912 to 297,216 cells)

| Design | Cells | Farfield | Drag, counts | Cm | Status |
|---|---|---|---|---|---|
| Baseline, sharp edge | 73,728 | 100 | 185.28 | -0.1081 | converged |
| Baseline, sharp edge | 294,912 | 100 | 188.36 | -0.1021 | converged 7.3 orders |
| same, SU2 on the same grids | both | 100 | 189.62 / 188.33 | -0.1035 / -0.1004 | converged |
| Sharp-edge optimum | 73,728 | 100 / 1000 | 110.34 / 106.16 | -0.0920 / -0.0915 | converged / lift 0.8242 |
| Sharp-edge optimum | 294,912 | 100 | about 111.7 | -0.0856 | time limit; residual stalled, forces steady, lift 0.8240 |
| Sharp-edge optimum | 294,912 | 1000 | 106.50 to 106.70 | -0.0853 | lift 0.8228 to 0.8239 |
| Free-edge optimum (0.1% opening at start) | 297,216 | 100 | about 110.2 | -0.0900 | time limit; read at lift 0.8235, corrected |
| Opened-edge optimum (clean run) | 297,216 | 1000 | about 105.8 | -0.0893 | time limit; read at lift 0.8231 to 0.8237, corrected |

Reading:
- The sharp edge is NOT the missing gain. ADflow's sharp-edge baseline on 73,728 cells is 3 counts below its own fine-mesh value, with a different angle and Cm, while SU2 on the same coarse grid is not. The 1.8-count gain of the sharp-edge optimum exists only on the coarser mesh.
- Farfield distance is the largest effect found, about 4 to 5 counts between 100 and 1000 chords on both meshes. C25's 105.24 (291,840 cells) has no stated farfield, so about 105.8 at 1000 chords is not a like-for-like comparison.
- On the finest mesh our optima sit above the Cm floor (-0.0893 and -0.0853 against -0.092), so optimizing on that mesh would have some Cm to spend: about 0.1 and 0.3 count by the multiplier (corrected).
- The "about" rows are being re-solved with the 4e-7 target used for the earlier 110.53 (names ending in _b), and checked in SU2. Grids deformed by IDWarp have their two span planes averaged for SU2; they are identical near the wall.

## Update 2026-12-17 02:40 UTC: finest-mesh readings and their noise

The L0 solves of the optimized designs do not converge tightly. Over 12 to 20 lift-matching steps near lift 0.824 the readings scatter:
- opened-edge optimum, 1000 chords: 105.0 to 106.4, middle about 105.8 (the file opt_L0_ff1000_b.json was saved at lift 0.8263, 106.31, so do not quote it as is)
- free-edge optimum, 100 chords: 109.6 to 110.9, middle about 110.5
- sharp-edge optimum, 100 chords: 111.0 to 111.7, middle about 111.3
So L0 numbers for these designs carry about +/-0.5 count, including the earlier 110.53, and the free edge shows no clear gain over 110.53 on L0. A claimed difference under 1 count on L0 needs tighter solves or the SU2 value.

## Pick by Monish 2026-12-17 02:20 UTC: 40 shape controls, free edge
Run rae2822_ffd42_L1: 42 FFD points = 40 shape variables plus alpha, L1, 100 chords, Cm floor -0.0938 on L1 so that L0 lands near -0.092, same area as the current design, started from the free-edge design re-meshed. The trailing edge may open freely but cannot close below roughly 0.03% chord, because closing it only pays on the coarser mesh. Started 02:35 UTC, up to 150 iterations. L0 at 100 and 1000 chords, the 1000-chord baseline and SU2 follow automatically.

## Plateau diagnosis of rae2822_ffd42_L1, 2026-12-17 04:35 UTC (requested by Monish)

Optimizer is SLSQP (not SNOPT). Evidence from the saved history, script cases/diagnose.py:

1. Optimizer stall: not the cause. 142 evaluations, none flagged as failed. Saved gradients predict the actual changes to about 1% or better in the objective. 93 to 94% of the drag gradient is explained by active constraints and limits (16% unexplained at gradient 38, 10% at 76, 6% at 140 in history numbering). Gain per 20 gradients: 0.64, 0.23, 0.27, 0.04, 0.09, 0.005 count. The last trial step (evaluation 142) landed on a poor point at 122 counts and the following flow solve is converging badly, but that came after the curve was already flat.
2. Design-space limit: yes, this is what flattens the curve. Lift, Cm (-0.0938) and area are active. Two variables sit on limits set by us, both at the trailing edge: lower_19 (+0.010 move limit) and te_open (-0.008 floor). Their prices are 0.011 and 0.038 count per 0.001 chord, so relaxing both by 0.005 chord is worth roughly 0.2 count at most on this mesh, and in the direction (closing the edge) that did not carry over to L0 before. He et al. 2019 saw the same saturation: 20 to 40 variables 1.16 counts, and on their C-mesh 20 to 100 variables 0.6 count. Ours: 111.61 to 110.35, 1.26 counts.
3. Evaluation shift: yes, and it is the larger effect. Same shape, different evaluation: 100 to 1000 chords is -4.3 counts (SU2 on the sharp-edge design: -3.8). The sharp-edge design gained 1.8 counts on L1 and lost about 0.8 on L0. L0 readings scatter by +/-0.5. Mesh deformation quality was not measured directly; flow solves at accepted designs still reach the 1e-10 target.

Conclusion: a saturated design space on L1, with a larger evaluation mismatch behind it. More iterations or more variables on L1 are not the fix. Matching fix: take the L0 and SU2 results already queued, then optimize on L0 itself at a farfield distance where drag has stopped changing.

Correction: the multiplier estimates given earlier in this file were too large by the constraint scale factors (Cm 3.6 to 4 times, area about 6.4 times). The table above now has the corrected values.