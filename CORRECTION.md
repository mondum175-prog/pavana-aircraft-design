# Correction, 21 December 2026

Two claims about viscous section drag have been withdrawn from this repository and from the PAVANA website.

**What went wrong.** The viscous (SU2 and ADflow) runs labelled "published airfoil" used the file `pavana-published.dat`. That file holds an early PAVANA shape, 13.9% thick, and not SuperFoil VT/DD 26246, which is 9.0% thick. The results therefore compared our airfoils with one of our own earlier shapes.

**What is withdrawn.**

- The claim that four new airfoils have less viscous drag than VT/DD 26246.
- The claim that our latest airfoil has less viscous section drag than VT/DD 26246, which was the evidence for the viscous benchmark gate.

**What changes.** The latest design passes 7 of 8 benchmark gates. The viscous gate is `not_assessed` until the comparison is repeated with the true VT/DD 26246 shape. We make no claim that our section drag or total drag is lower than that of the published airfoil.

**What still stands.** The induced-drag results, for the wing alone and for the trimmed wing and tail, loaded the correct VT/DD 26246 shape (`ml-pipeline/data/superfoil-vt-dd-26246-native-grid.dat`) and are unchanged. Comparisons with DFVLR R4, the NASA airfoils and the stock section are also unaffected.

**Raw data.** The solver outputs are kept, with a `correction` field in the JSON files. In the CSV files and airfoil folders, `pavana-published` refers to the early PAVANA shape and must not be read as VT/DD 26246.
