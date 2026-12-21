# PAVANA Airfoil Lab

Design your own airfoil and test it in a live virtual wind tunnel. Companion to the PAVANA showcase site (https://pavana-khaki.vercel.app), with the same glass design system in a black, midnight and purple theme.

- **Design:** drag 12 control points (CST / Bernstein weights) or set NACA four-digit parameters. Import and export Selig `.dat` files, share a design by link.
- **Wind tunnel:** animated smoke, streamlines and pressure field from a Hess–Smith panel method (160 panels), with angle of attack, Reynolds and Mach number.
- **Results:** pressure distribution, lift curve and drag polar, with an optional NACA 0012 baseline.
- **Physics:** Kármán–Tsien compressibility, Thwaites / Michel / Head boundary layer, Squire–Young drag, Kirchhoff stall model. All in `js/aero.js`, plain JavaScript, no dependencies.

The hangar background is rendered procedurally by `tools/render_hangar.py` (numpy + Pillow); no photographs are used.

## Run locally

```bash
node server.js        # http://localhost:4173
npm test              # physics checks (NACA 0012 lift slope, zero-lift angle, drag range, ...)
```

## Vercel

No framework. Vercel runs `npm run build`, which copies the static files into `dist`.
