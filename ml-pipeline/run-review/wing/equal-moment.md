# Wing sections scored at equal moment

> Withdrawn 22 December 2026: the induced-drag comparisons and gate scores below came from wing runs that changed the airfoil only at the kink station, with an unreliable drag reading. See [CORRECTION.md](../../../CORRECTION.md).

Generated 2026-12-21 04:22 UTC. Interim rows are marked; searches still running are refreshed on every sync.

Each section is put on the same PAVANA wing and tail and given its own twist search (VSPAERO, 19x49 panels, trimmed at three lift points, tail limit -6 deg enforced). A section with a large nose-down moment therefore pays for it in trimmed induced drag. Section drag is ADflow RANS at Mach 0.72, Re 5.4e6, CL 0.50, 1000 chords.

| Section | Max thickness | Section Cm | Section drag, finest mesh (counts) | Section drag, middle mesh (counts) | Trimmed induced drag vs published | Mean trimmed CDi (counts) | Most negative tail angle (deg) | Tail limit | Search status |
|---|---|---|---|---|---|---|---|---|---|
| PAVANA w2 (three-lift, Cm floor -0.058) | 14.0% | -0.054 | 110.9 | 115.8 | -10.4% | 77.3 | -5.81 | within 0.5 deg | finished, 161 designs |
| PAVANA cmP04 (three-lift, Cm floor -0.04) | 14.0% | ? | not run | not run | -11.8% | 76.1 | -5.37 | ok | finished, 12 designs |
| PAVANA cm10 (three-lift, Cm floor -0.10) | 14.0% | -0.072 | not run | 114.6 | -8.5% | 78.9 | -5.95 | within 0.5 deg | finished, 137 designs |
| PAVANA w1 (single-lift) | 14.0% | -0.057 | 110.0 | not run | -9.3% | 78.2 | -5.88 | within 0.5 deg | finished, 15 designs; search stopped early at 15 designs |
| PAVANA stock section | 13.9% | -0.106 | 110.7 | 115.6 | -2.2% | 84.1 | -5.15 | ok | finished, 144 designs |
| DFVLR R4 | 13.4% | -0.145 | 107.0 | 110.8 | +1.7% | 87.3 | -5.74 | within 0.5 deg | finished, 217 designs |
| NASA SC(2)-0614 | 14.0% | -0.145 | 111.5 | 116.4 | +1.8% | 87.4 | -5.47 | ok | finished, 257 designs |
| NASA SC(2)-0714 | 14.0% | -0.174 | not run | 121.0 | +6.6% | 91.4 | -5.16 | ok | finished, 135 designs |
| Published SuperFoil VT/DD 26246 | 9.0% | withdrawn | withdrawn | not run | 0.0% (reference) | 85.9 | -3.33 | ok | reference; reference wing; thinner section |

Notes

- Corrected 21 December 2026: the section Cm and section drag once listed for the published airfoil belonged to an early PAVANA shape and were withdrawn. See [CORRECTION.md](../../../CORRECTION.md).
- Trimmed induced drag is wing plus tail only, inviscid. Fuselage and engines are not modelled.
- 'vs published' is the mean ratio of trimmed induced drag at the three lift points against the published VT/DD 26246 wing on the same panel density; negative is better.
- Section drag and trimmed induced drag are not added into one number here: the section value is 2D at CL 0.50 and the wing value is 3D at wing CL 0.30 to 0.40, so a sum would need a sweep and area conversion that has not been validated.
- The published section is 9.0% thick; every other row is 13.4% to 14.0%. Thinner sections have lower drag for reasons unrelated to shape quality.
- Boeing 737 sections are left out: the UIUC files have 45 points and the one run that finished (97.9 counts, 10.8% thick) is not trustworthy.
- Exploratory only, not ranked: 'thin' (our section with local thickness allowed down to 90% of stock) reads 112.8 counts on the middle mesh; 'r4opt' (DFVLR R4 re-optimised) is still being checked.
