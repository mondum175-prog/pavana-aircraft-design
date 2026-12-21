"use strict";

// Every number on the site comes from this file. Sources: the pavana-ml-rebuild
// results/ reports, the FRONTIER//26 write-up, and the PAVANA compilation README.
// Update here, and the page follows.
window.PAVANA_DATA = {
  asOf: "20 December 2026",

  // Result 1: wing alone, induced-drag reduction vs the published SuperFoil
  // VT/DD 26246 wing at stock twist. Mean of CL 0.30, 0.35, 0.40 at Mach 0.78.
  wingAlone: [
    { label: "PAVANA wing, coarse 7×17 mesh", note: "Optimizer's first claim, later shown to be too high", value: 10.79, series: "ours", faded: true },
    { label: "PAVANA wing, 19×49 mesh", note: "Re-measured on a finer mesh", value: 8.04, series: "ours" },
    { label: "PAVANA wing, 25×65 mesh", note: "Finest mesh: the number we stand behind", value: 7.89, series: "ours" },
    { label: "Published airfoil, same twist, 19×49", note: "Like-for-like control", value: 8.54, series: "reference" }
  ],
  wingAlonePerLift: {
    // Ratios to the published wing on the 25×65 mesh (lower is better).
    cl: [0.30, 0.35, 0.40],
    ratio: [0.9082, 0.9230, 0.9321]
  },

  // Result 2: trimmed (wing + horizontal tail) induced drag vs the published
  // airfoil trimmed the same way. Positive = more drag than the reference.
  trim: [
    { label: "Wing-alone winner, once trimmed", value: 20.4, note: "Its nose-down pitching moment forces a large tail download" },
    { label: "Trimmed-drag winner, 19×49 mesh", value: -11.78, note: "Searched for trimmed drag directly" },
    { label: "Trimmed-drag winner, 25×65 mesh", value: -11.95, note: "Confirmed on the finest mesh; static margin 16.7%" }
  ],

  // Result 3: SU2 RANS 2D section drag at Mach 0.72, Re 5.4 million, section CL 0.50.
  viscousFinest: [
    { label: "Stock A-71 airfoil", value: 0.01273, series: "stock" },
    { label: "Published SuperFoil", value: 0.01282, series: "reference" },
    { label: "Earlier PAVANA pick", value: 0.01363, series: "ours" }
  ],
  viscousTrap: { coarse: -19, finest: 6.2, meshShift: 25 },
  trimmedWinnerSection: { ours: 0.0251, stock: 0.0175 },

  // Latest result: the three-lift PAVANA section (w2) on the A-71 wing and tail,
  // with its own twist search, verified on the finest 25×65 mesh.
  // Source: pavana-ml-rebuild run-review/wing/wing-checks/w2t-verify.json.
  latest: {
    trimmedFinest: 10.52,   // % less mean trimmed induced drag vs published, 25×65
    trimmedFine: 10.37,     // same on 19×49
    gatesPassed: 8,
    viscous: { ours: 0.01095, published: 0.01109 } // SU2 RANS 2D section, CL 0.50
  },

  // Equal-moment ranking: every section on the same wing and tail, each with its
  // own twist search, trimmed at CL 0.30, 0.35, 0.40 (VSPAERO 19×49, tail limit
  // −6°). Trimmed induced drag vs the published section (lower is better).
  // Finished searches only. Source: run-review/wing/equal-moment.md.
  equalMoment: [
    { label: "PAVANA section", note: "Three-lift design, 161 designs searched", value: -10.4, series: "ours" },
    { label: "PAVANA section, looser moment limit", short: "PAVANA, looser moment limit", note: "137 designs searched", value: -8.5, series: "ours" },
    { label: "Published SuperFoil VT/DD 26246", note: "Reference", value: 0, series: "reference" },
    { label: "DFVLR R4", note: "Classic German supercritical airfoil", value: 1.7, series: "worse" },
    { label: "NASA SC(2)-0614", note: "Classic NASA supercritical airfoil", value: 1.8, series: "worse" }
  ],

  // The eight-gate benchmark. Statuses are copied from the benchmark reports.
  gates: [
    { name: "Lower induced drag than the published reference at every lift point", wing: "pass", trimmed: "pass", detail: "Trimmed design: 14.4%, 11.7% and 9.8% lower at CL 0.30, 0.35 and 0.40" },
    { name: "Mesh independence: gain moves under 1 point between the two finest meshes", wing: "pass", trimmed: "pass", detail: "11.78% on 19×49 and 11.95% on 25×65" },
    { name: "Independent viscous (SU2 RANS) check does not lose to the reference", wing: "na", trimmed: "fail", detail: "Section drag 0.0251 vs 0.0175 for the stock airfoil: removing aft camber creates a shock at cruise Mach" },
    { name: "Thickness and fuel volume no worse than the stock wing", wing: "pass", trimmed: "pass", detail: "Max thickness 13.92% of chord, planform unchanged, so tank volume is unchanged" },
    { name: "Trim: |Cm| < 0.001 inside the control limits", wing: "na", trimmed: "pass", detail: "Residual Cm 4×10⁻⁷, tail incidence −4.9° to −5.5°" },
    { name: "Positive static margin", wing: "na", trimmed: "pass", detail: "16.7% of the reference chord" },
    { name: "Span no more than 42 m", wing: "pass", trimmed: "pass", detail: "39.14 m" },
    { name: "Every solver history converged", wing: "pass", trimmed: "pass", detail: "All histories accepted" }
  ],

  // Search convergence: best design so far, % induced-drag reduction vs the
  // published wing on the same mesh, by search round.
  convergence: [
    { label: "Twist search, coarse mesh", points: [9.94, 10.78, 10.79, 10.79, 10.79, 10.79, 10.79, 10.79, 10.79], series: "ours", dashed: true },
    { label: "Published-airfoil twist, 19×49", points: [8.48, 8.54, 8.54, 8.54, 8.54], series: "reference" },
    { label: "Trimmed camber + twist, coarse", points: [8.27, 8.32, 8.33, 8.33, 8.34, 8.36, 8.36, 8.37, 8.37, 8.37, 8.37, 8.37], series: "third" },
    { label: "Twist search, 19×49", points: [7.77, 8.03, 8.04, 8.04, 8.04, 8.04], series: "ours" }
  ],

  // Compiled open dataset (draft, not yet published).
  dataset: [
    { source: "AeroVerse", category: "Conceptual whole aircraft", license: "CC BY 4.0", records: 104705 },
    { source: "PAVANA v0.1.0", category: "Aluminium box beam, analytical", license: "CC BY 4.0", records: 39994 },
    { source: "DeepJEB++ v1.2", category: "Jet-engine bracket, FEA", license: "ODC-By 1.0", records: 15360 },
    { source: "Purdue Transonic Wing", category: "Transonic wing, aerostructural", license: "CC BY 4.0", records: 2471 },
    { source: "DeepJEB v1.0", category: "Jet-engine bracket, FEA", license: "ODC-By 1.0", records: 2138 }
  ],

  beams: {
    cases: 65536,
    feasible: 39994,
    lighterThan6061: 13388,
    bothFeasible: 39576
  },

  model: {
    trials: 218248,
    frontierErrorPercentOfRange: 0.018,
    randomErrorPercentOfRange: 0.067
  }
};
