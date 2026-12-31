# PAVANA site

Public showcase for PAVANA: AI-driven airliner wing design on one home PC, verified by CFD. It is the demo and code link for the FRONTIER//26 (SHIP track) submission.

This site started as a copy of the Pristine Skies Score Calculator (`pristine-skies`, branch `history/calculator`). The calculator, the 3D flight intro and the aircraft art were removed. The page now presents PAVANA's mission, its correction notes, a viscous mesh study, the candidate airfoils, a short outline of the drag model, and the compiled open dataset.

## Where the numbers come from

Every figure on the page is in [`data.js`](data.js), so a results update is a one-file edit. Sources:

- The SU2 mesh-study reports and the drag-model accuracy report (`results/airfoil-surrogate-report.json`)
- The FRONTIER//26 write-up (`devpost-submission.md`)
- The PAVANA compilation README and `pavana-sustainable-structures` v0.1.0

The induced-drag results and the benchmark score were withdrawn on 22 December 2026. `npm test` checks that they stay off the page, and checks the wing trial count and the 164,667-record total.

The airfoil drawings are inline SVG in `index.html`, using the same outlines as `assets/airfoils-overlay.svg` and `assets/airfoils-true-scale.svg`. Blue is always PAVANA and orange is always the published reference.

## Run locally

```bash
node server.js        # http://localhost:4173
npm test
```

## Vercel

No framework. Vercel runs `npm run build`, which copies the static files into `dist`.
