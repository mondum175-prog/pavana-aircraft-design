# Correction, 22 December 2026

The induced-drag results have been withdrawn from this repository and from the PAVANA website.

**What went wrong.** Our wing runs changed the airfoil only at the kink station, not along the full span, so they did not measure a wing built from each airfoil. We estimate that about half of the gain reported for our w2 airfoil against the published one came from twist rather than from the airfoil. The drag reading taken from the solver was also unreliable.

**What is withdrawn.**

- 7.9% less induced drag for the wing alone.
- 12.0% and 10.5% less trimmed induced drag for the wing and tail.
- 5.9% and 4.5% less trimmed induced drag for two earlier airfoils.
- 11.5% less trimmed induced drag than NASA SC(2)-0614 and DFVLR R4.
- The score of 7 of 8 benchmark gates. Five of those gates rested on the affected runs.

**The viscous check.** We repeated it with the correct VT/DD 26246 shape. In SU2 at a lift coefficient of 0.50, the published airfoil has 88.2 drag counts and our w2 airfoil has 109.5, so this gate fails. The published airfoil is 9.0% thick and w2 is 14.0% thick.

**What comes next.** We are solving the wings again with each airfoil placed at the root, kink and tip, and with its own twist search. New figures will be added only after they have been verified.

**Raw data.** The solver outputs are kept, with a `correction` field in the JSON reports. Gates that rested on the affected runs are marked `not_assessed`. The CSV files, trial lists, logs and databases are unchanged and must not be used for these comparisons.

# Correction, 21 December 2026

Two claims about viscous section drag have been withdrawn from this repository and from the PAVANA website.

**What went wrong.** The viscous (SU2 and ADflow) runs labelled "published airfoil" used the file `pavana-published.dat`. That file holds an early PAVANA shape, 13.9% thick, and not SuperFoil VT/DD 26246, which is 9.0% thick. The results therefore compared our airfoils with one of our own earlier shapes.

**What is withdrawn.**

- The claim that four new airfoils have less viscous drag than VT/DD 26246.
- The claim that our latest airfoil has less viscous section drag than VT/DD 26246, which was the evidence for the viscous benchmark gate.

**What changed.** The benchmark score was lowered on 21 December and has since been withdrawn.

**Raw data.** The solver outputs are kept, with a `correction` field in the JSON files. In the CSV files and airfoil folders, `pavana-published` refers to the early PAVANA shape and must not be read as VT/DD 26246.
