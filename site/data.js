"use strict";

// Every number on the site comes from this file. Sources: the pavana-ml-rebuild
// results/ reports, the FRONTIER//26 write-up, and the PAVANA compilation README.
// Update here, and the page follows.
window.PAVANA_DATA = {
  asOf: "22 December 2026",

  // Viscous mesh study: SU2 RANS 2D section drag at Mach 0.72, Re 5.4 million, section CL 0.50.
  viscousFinest: [
    { label: "Stock A-71 airfoil", value: 0.01273, series: "stock" },
    { label: "Earlier PAVANA pick", value: 0.01363, series: "ours" }
  ],
  viscousTrap: { finestVsStock: 7.1, meshShift: 25 },

  // The induced-drag results, equal-moment ranking and benchmark gates were
  // withdrawn on 22 December 2026. See the correction note on the page.

  // Compiled open dataset (draft, not yet published).
  compiledRecords: 164667,
  dataset: [
    { source: "AeroVerse", category: "Conceptual whole aircraft", license: "CC BY 4.0", records: 104705 },
    { source: "PAVANA v0.1.0", category: "Aluminium box beam, analytical", license: "CC BY 4.0", records: 39994 },
    { source: "DeepJEB++ v1.2", category: "Jet-engine bracket, FEA", license: "ODC-By 1.0", records: 15360 },
    { source: "Purdue Transonic Wing", category: "Transonic wing, aerostructural", license: "CC BY 4.0", records: 2471 },
    { source: "DeepJEB v1.0", category: "Jet-engine bracket, FEA", license: "ODC-By 1.0", records: 2137 }
  ],

  beams: {
    cases: 65536,
    feasible: 39994,
    lighterThan6061: 13388,
    bothFeasible: 39576
  },

  model: {
    trials: 218247,
    duplicateTrialsRemoved: 1,
    randomErrorPercentOfRange: 0.067
  }
};
