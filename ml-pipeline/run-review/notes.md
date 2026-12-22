# What is running now and why (updated 2026-12-19 01:06 UTC)

> Withdrawn 22 December 2026: the induced-drag comparisons and gate scores below came from wing runs that changed the airfoil only at the kink station, with an unreliable drag reading. See [CORRECTION.md](../../CORRECTION.md).

- 2026-12-21 03:55 UTC: cmP04 optimisation finished (coarse mean 128.41 vs 127.21 for w2, Cm -0.040). Its middle-mesh three-lift check is running, and its wing twist search (trimB\cmP04-19x49, chain-eq2.ps1) was started to see whether the smaller moment buys more trimmed induced drag than the 1.2 counts of section drag it costs.
- 2026-12-21 02:50 UTC: cmP02 (moment floor -0.02) stopped by hand and not restarted: after 82 iterations it could not hold lift 0.50 with that moment and the mean drag was 157 counts and rising. cmP04 (floor -0.04) is feasible, coarse mean 128.57 against 127.21 for w2, still running.
- 2026-12-21 01:05 UTC: all equal-moment twist searches are finished or were ended by hand once flat for hours (sc0614 238 designs, cm10 129, sc0714 131, stock 133); equal-moment.md is final for these rows. Pattern: the less nose-down the section, the lower the trimmed induced drag (w2 -10.4%, cm10 -8.5%, stock -2.2%, R4 +1.7%, SC(2)-0614 +1.8%, SC(2)-0714 +6.6%). Next runs started for that reason: 'cmP04' and 'cmP02' = the w2 three-lift optimisation repeated with a TIGHTER moment floor (-0.04 and -0.02), to find where section-drag cost overtakes trim gain; each gets a wing twist search afterwards. cm10m (middle-mesh continuation) still running.
- 2026-12-20 15:05 UTC: r4opt_L1 hit its limit without a result and was stopped by hand (not restarted). Its CL 0.50 value, 108.67 counts, is recorded in wing/r4opt_L1_stalled.json as residual-stalled, not converged.
- 2026-12-20 13:55 UTC: trim chain status. Each twist search takes about 6 hours (VSPAERO, about 200 designs), so the chain was split in two at 13:03 UTC: chain-eq.ps1 = DFVLR R4 (finished 06:57 UTC, 217 designs, there is no second round), SC(2)-0614 (196 designs, still searching), then SC(2)-0714; chain-eq2.ps1 = cm10 (just started), then stock. run-review/wing/equal-moment.md is now written on every sync with interim rows marked. r4opt_L1 is not hung: every lift-matching step runs to the iteration cap because the residual stalls near 1.4e-8 to 3e-8 against a 3e-8 target with steady forces (108.67 counts at CL 0.50); it has a 300-minute limit and ends by about 14:30 UTC, after which the number is reported as residual-stalled.
- 2026-12-20 10:10 UTC: 'thin' finished (middle mesh 112.76 / 111.54 / 114.49, local thickness down to 90% of stock) and 'r4opt' finished its optimisation (coarse mesh mean 121.18 to 118.92). Started 'cm10m': the rule-compliant cm10 design continued directly on the middle mesh (L1, three lift points, 8 ranks, up to 20 h), because coarse-mesh gains only partly carry over.
- 2026-12-20 06:10 UTC: two more three-lift optimisations started on the idle ADflow cores (wingmpx.sh, coarse mesh, then a middle-mesh check): 'thin' = our cm10 design continued with every local thickness allowed down to 85% of stock (area still kept), to see how much the thickness rule costs; 'r4opt' = the DFVLR R4 section itself optimised with its thickness and area kept and the moment free, to see how much better than R4 the optimiser can get from that starting point. Finest-mesh results in: DFVLR R4 107.01 / 105.90 / 108.37 and SC(2)-0614 111.53 / 110.59 / 112.48 at CL 0.50 / 0.45 / 0.55 (w2: 110.95 / 109.36 / 114.19).
- RESUMED 2026-12-20 04:10 UTC at the owner's request (everything, full speed). Owner's pick: 'Score sections at equal moment'. Running: (1) trimB\chain-eq.ps1: twist search on the wing (VSPAERO, trimmed, tail limit -6 deg enforced) for DFVLR R4, SC(2)-0614, SC(2)-0714, stock and cm10, so each section's pitching moment is paid for in trimmed induced drag; w1 and w2 already have this. (2) wingmpc.sh cm10: finishing the three-lift optimisation with the moment floor at -0.10. (3) cmpL0.sh: finest-mesh ADflow checks of DFVLR R4 and SC(2)-0614. Skipped: Boeing 737 sections (45-point files never converged) and cm15 (identical to cm10).

- 2026-12-19 05:00 UTC: cm15 stopped by hand; it was identical to cm10 step for step (the moment sits near -0.073, so neither floor is active). cm10 continues. DFVLR R4 wing search finished its first round: best R4 wing has 2.1% MORE trimmed induced drag than published (w2: 10.4% less).
- RESUMED 2026-12-19 01:50 UTC at the owner's request. Running: (1) cmp.sh, the two Boeing 737 comparison sections; (2) trimB\r4-19x49 then r4-verify: the DFVLR R4 section on the PAVANA wing with its own twist search and the 8 checks, to see whether R4's lower section drag (about 5 counts below w2) survives its three-times-larger nose-down moment once the aircraft is trimmed; (3) wingmpc.sh cm10 and cm15: the w2 three-lift optimisation repeated with the pitching-moment floor loosened from -0.058 to -0.10 and -0.15 (wing/optMP_L2_cm10, _cm15), to measure what the moment limit costs in section drag.

- RAE 2822 case is closed as a tie with He 2019 (see rae2822-final-summary.md). Nothing is running on it any more.
- The "CL 0.76 off-design run on the RAE design" was the last point of a lift sweep (cases/polar.sh: baseline and 40-control optimum at CL 0.76 to 0.84, ADflow L1, 1000 chords) meant to show how the single-point optimum behaves away from its design lift. That point never settled inside its 120-minute limit and the watchdog kept restarting it, so it looked permanent. Stopped by hand at 22:55 UTC on Dec 18; no result is claimed from it.
- FINISHED 2026-12-19 00:10 UTC (7 of 8 checks after the 2026-12-21 correction, viscous check open; 10.52% on 25x65; wing/wing-checks/w2t-verify.json): trimB\w2-19x49 (VSPAERO): twist re-search for the multi-point wing section w2, because w2 was first verified with the twist found for w1. Followed by the 8-check verification (w2t-verify).
- cases/cmp.sh (ADflow, L1, 1000 chords): SC(2)-0614, SC(2)-0714, DFVLR R4 and Boeing 737 sections at Mach 0.72, Re 5.4e6, CL 0.50 / 0.45 / 0.55, so the comparison airfoils have numbers at the same conditions and mesh family as the PAVANA wing sections. Results land in run-review/wing as cmp_*.json.
- Wing-section records are in run-review/wing: optimizer histories (optA_b3_L1 = single-point run that produced w1; optMP_L2 = three-lift run that produced w2; optMP_L1 = abandoned, too slow), result JSONs, log tails, SU2 same-grid results, wing check reports.
- Finished today: w2 against an early PAVANA section (labelled "published" in error, see CORRECTION.md) at 100 chords, finest mesh (wing/w2_L0_ff100.json, publishedmp_L0_ff100.json).
# Changes to the runs (newest first)

- 2026-12-15 04:20 UTC: run-review/ snapshot added to every 3-hourly sync. Per-run solver output tails are not included (the raw solver folders are large); failures.md lists each case that ended without a result since the previous sync, and the job logs are tailed.
- 2026-12-15 04:15 UTC: watchdog added (restarts benchmark, optimizer and sync if dead; keeps Windows awake; starts at logon).
- 2026-12-15 03:55 UTC: optimizer switched from SU2 (mesh scale 0.7, about 16k cells, 298 counts for the RAE 2822 baseline, 4 designs in 3 hours) to ADflow level 2 (about 18.6k cells, 196.5 counts, about 20 s per design). 4 workers x 2 MPI ranks. Sharp trailing edges are opened to 0.1% chord by the ADflow script.
- 2026-12-15 03:26 UTC: main SU2 benchmark cut from 10 to 3 workers.
- 2026-12-15 01:15 UTC: at the owner's request the solvers run at below-normal priority on 16 of 20 CPU threads.
- 2026-12-15 01:12 UTC: SU2 RAE 2822 run started at mesh scale 0.3 (62.7k cells).
- Known issue: on ADflow level 2 the RAE 2822 baseline moment is -0.107 (L1 -0.102, L0 -0.100) against the -0.092 floor, so the search must remove nose-down moment first.
- Known issue: SU2 meshes at scale 1.0 to 0.5 are far from mesh-converged; SU2 numbers at those scales are only for ranking, not for comparison with published drag.
- 2026-12-15 05:00 UTC: logs/failed-runs.md added (reason and last 50 console lines for each SU2 run without a result; first copy covers everything since the start). Watchdog log now records the reason for each restart. Local review schedule cancelled; the cloud review is the only one.
- 2026-12-15 05:22 UTC: review pick 'Use ADflow's gradients' in progress: installing pyGeo, IDWarp, pyOptSparse in WSL (~/pavana-xcheck/adjoint) for adjoint optimization of the RAE 2822 case; the surrogate search keeps running meanwhile.
- 2026-12-15 10:55 UTC: adjoint toolchain installed and working (pyGeo, pySpline, IDWarp, pyOptSparse 2.17.2 SLSQP). RAE 2822 ADODG case: L2 optimum 119.5 counts (Cm -0.0920), continued on L1 to 112.6 counts (Cm -0.0896, area ratio 0.99997, 16 iterations, stopped at iteration limit, not converged); independent remesh and re-solve of the exported coordinates on L1 gives 112.5. L0 (297k) confirmation running. Results are copied to run-review/adjoint/ on every sync.
- 2026-12-15 11:10 UTC: black-box surrogate search stopped (best 125 counts on L2; STOP file in lab-opt-adflow). Adjoint optimization continued on L1 from the 112.6-count design with area >= 1.0001 x baseline and up to 200 iterations (cases/rae2822_opt_L1_cont), followed automatically by independent L1 and L0 re-solves. First adjoint design: L0 re-solve 110.1 counts (converged 6.8 orders only, about +/-0.5), Cm -0.0871, baseline 190.1 on the same mesh. SU2 cross-check of that design started at mesh scale 0.3 (lab-xcheck03).
- 2026-12-15 16:20 UTC: review picks implemented. (a) "Run SU2 on ADflow's meshes": tools/adflow-xcheck/cgns_to_su2.py converts the pyHyp O-grids node for node; pavana_ml/su2_same_grid.py solves them (SA, JST, ILU, CFL to 100, Cauchy test on lift and drag at 1e-7, angle corrected until CL matches to 2e-4). Results: run-review/su2-same-grid/. Baseline L2: SU2 207.9 counts against ADflow 196.5 (+11.4); L1 and L0 running. (b) "One clean optimizer run": cases/rae2822_opt_L1_clean, one SLSQP run up to 300 iterations from the rae2822_opt_L1_cont design; history in run-review/adjoint/clean-run-history.csv.
- Checked before starting (b): the L1_cont run had already ended by itself (112.32 counts, SLSQP reported convergence at its 1e-6 tolerance). Scaled multipliers were CL 0.84, Cm 0.36, area 0.64; KKT residual 0.8% of the gradient norm. Steps were mostly well inside the move limit, and the gain per step grew inside the one longer round, which supports the restart diagnosis. Constraints rescaled so multipliers are about 1; SLSQP tolerance tightened to 1e-8; area floor 1.00014 in the optimizer, equal to about 1.0001 by polygon.
- L1_cont design re-solved independently: 112.20 counts on L1 (Cm -0.0920), 110.33 on L0 (Cm -0.0895). The small KKT residual suggests little drag is left with these 21 shape variables on L1.
- The old SU2 cross-check on our own gmsh grid (lab-xcheck03) ended solver_incomplete and is superseded by (a).

- 2026-12-17 02:35 UTC: Monish picked '40 shape controls, free edge'. Run rae2822_ffd42_L1 started (details in audit/audit.md).

- 2026-12-17 04:35 UTC: plateau diagnosis of the 40-control run in audit/audit.md (design space saturated on L1, evaluation shift larger). Monish wants plateaus diagnosed (stall / capacity / distribution shift) before running longer.

## Adjoint (gradient-based) optimizer, automatic line written 2026-12-21T04:22:34.765134+00:00

- install: pyGeo, IDWarp, pyOptSparse present in WSL env (see adjoint/README.md)
- results so far:
  - rae2822_ffd62_L0_ff1000-result: CD 0.0 counts, Cm -0.09199498693378619, cells None, converged None
  - rae2822_opt_L1-result: CD 112.6 counts, Cm -0.08956535136795084, cells 74304, converged False
  - rae2822_opt_L1_clean-result: CD 112.2 counts, Cm -0.09199999857321316, cells 74304, converged True
  - rae2822_opt_L1_cont-result: CD 112.3 counts, Cm -0.09200000620142541, cells 74304, converged True
  - rae2822_opt_L2-result: CD 119.5 counts, Cm -0.09199998684995446, cells 18576, converged False
  - rae2822_te_sharp_final-result: CD 110.3 counts, Cm -0.09199924300274871, cells 73728, converged False
  - resolve-optL1_L0: CD 110.1 counts, Cm -0.08712833324637922, cells 297216, converged True
  - resolve-optL1_L1: CD 112.5 counts, Cm -0.0895775655672627, cells 74304, converged True
  - resolve-optL1clean_L0: CD 110.5 counts, Cm -0.0894353442904788, cells 297216, converged True
  - resolve-optL1clean_L1: CD 112.1 counts, Cm -0.09193675605427959, cells 74304, converged True
  - resolve-optL1cont_L0: CD 110.3 counts, Cm -0.08946407144336191, cells 297216, converged True
  - resolve-optL1cont_L1: CD 112.2 counts, Cm -0.09201585445793287, cells 74304, converged True
  - resolve-optL2_L1: CD 114.4 counts, Cm -0.08589402131529655, cells 74304, converged True
  - resolve-optL2_L2: CD 119.2 counts, Cm -0.09202132279105327, cells 18576, converged True
- processes:
```
utc 2026-12-21T04:22:34Z
running:
  65973 timeout -k 30 20h nice -n 19 /home/monish/pavana-xcheck/adjoint/opt_airfoil.sh wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 -
  65973 /bin/bash /home/monish/pavana-xcheck/adjoint/opt_airfoil.sh wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 --ffd-points 42 --le
  65953 prterun --bind-to none -np 8 python /home/monish/pavana-xcheck/adjoint/opt_airfoil.py wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles
  65953 python /home/monish/pavana-xcheck/adjoint/opt_airfoil.py wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 --ffd-points 42 --level
  65953 python /home/monish/pavana-xcheck/adjoint/opt_airfoil.py wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 --ffd-points 42 --level
  65953 python /home/monish/pavana-xcheck/adjoint/opt_airfoil.py wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 --ffd-points 42 --level
  65953 python /home/monish/pavana-xcheck/adjoint/opt_airfoil.py wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 --ffd-points 42 --level
  65953 python /home/monish/pavana-xcheck/adjoint/opt_airfoil.py wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 --ffd-points 42 --level
  65953 python /home/monish/pavana-xcheck/adjoint/opt_airfoil.py wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 --ffd-points 42 --level
  65953 python /home/monish/pavana-xcheck/adjoint/opt_airfoil.py wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 --ffd-points 42 --level
  65953 python /home/monish/pavana-xcheck/adjoint/opt_airfoil.py wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 --ffd-points 42 --level
   3222 timeout -k 30 300m nice -n 19 /home/monish/pavana-xcheck/adjoint/opt_airfoil.sh wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 
   3222 /bin/bash /home/monish/pavana-xcheck/adjoint/opt_airfoil.sh wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 --ffd-points 42 --le
   3202 prterun --bind-to none -np 5 python /home/monish/pavana-xcheck/adjoint/opt_airfoil.py wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles
   3202 python /home/monish/pavana-xcheck/adjoint/opt_airfoil.py wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 --ffd-points 42 --level
   3202 python /home/monish/pavana-xcheck/adjoint/opt_airfoil.py wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 --ffd-points 42 --level
   3202 python /home/monish/pavana-xcheck/adjoint/opt_airfoil.py wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 --ffd-points 42 --level
   3202 python /home/monish/pavana-xcheck/adjoint/opt_airfoil.py wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 --ffd-points 42 --level
   3202 python /home/monish/pavana-xcheck/adjoint/opt_airfoil.py wing/pavana-b3.dat --mach 0.72 --reynolds 5.4e6 --cl 0.50 --farfield 1000 --robust --l2conv 3e-8 --ncycles 9000 --ffd-points 42 --level
```
