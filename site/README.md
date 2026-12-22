# PAVANA site

Public showcase for PAVANA: AI-driven airliner wing design on one home PC, verified by CFD. It is the demo and code link for the FRONTIER//26 (SHIP track) submission.

This site started as a copy of the Pristine Skies Score Calculator (`pristine-skies`, branch `history/calculator`). The calculator, the 3D flight intro and the aircraft art were removed. The page now presents PAVANA's verified results, the 8-gate benchmark, a short outline of the drag model, and the compiled open dataset.

## Where the numbers come from

Every figure on the page is in [`data.js`](data.js), so a results update is a one-file edit. Sources:

- `pristine-skies` branch `pavana-ml-rebuild`, `results/benchmark-report-wing.json`, `results/benchmark-report-trimmed-induced-winner.json`, `results/*-status.json` and `results/airfoil-surrogate-report.json`
- The FRONTIER//26 write-up (`devpost-submission.md`)
- The PAVANA compilation README and `pavana-sustainable-structures` v0.1.0

`npm test` checks the key claims (7 of 8 gates, no viscous claim against the published airfoil, the 164,668 total, the 7.89% finest-mesh figure) so they can't drift by accident.

## Run locally

```bash
node server.js        # http://localhost:4173
npm test
```

## Vercel

No framework. Vercel runs `npm run build`, which copies the static files into `dist`.
