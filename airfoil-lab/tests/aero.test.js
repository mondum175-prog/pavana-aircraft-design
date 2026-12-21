"use strict";
const test = require("node:test");
const assert = require("node:assert");
const A = require("../js/aero.js");

function solve(m, p, t) { const w = A.nacaWeights(m, p, t); return new A.Solver(w.upper, w.lower, 80); }

test("NACA 0012 is symmetric: no lift or moment at zero incidence", () => {
  const r = solve(0, 0, 0.12).analyze({ alpha: 0, Re: 3e6 });
  assert.ok(Math.abs(r.Cl) < 1e-6);
  assert.ok(Math.abs(r.Cm) < 1e-6);
});

test("NACA 0012 lift slope matches inviscid theory with thickness (about 0.12 per degree)", () => {
  const S = solve(0, 0, 0.12), a = S.analyze({ alpha: 5, Re: 3e6 });
  assert.ok(Math.abs(a.ClInviscid - 0.602) < 0.01, `Cl ${a.ClInviscid}`);
});

test("NACA 2412 zero-lift angle is near -2.1 degrees (thin airfoil theory)", () => {
  const S = solve(0.02, 0.4, 0.12);
  const c0 = S.analyze({ alpha: 0 }).ClInviscid, c2 = S.analyze({ alpha: 2 }).ClInviscid;
  const a0 = -c0 / ((c2 - c0) / 2);
  assert.ok(a0 < -1.9 && a0 > -2.4, `alpha0 ${a0}`);
});

test("cambered airfoils have a nose-down moment", () => {
  assert.ok(solve(0.04, 0.4, 0.12).analyze({ alpha: 2 }).Cm < -0.09);
});

test("drag estimate is in a sensible range for a clean airfoil", () => {
  const r = solve(0, 0, 0.12).analyze({ alpha: 0, Re: 3e6 });
  assert.ok(r.Cd > 0.004 && r.Cd < 0.012, `Cd ${r.Cd}`);
});

test("lift bends over near stall once the flow separates", () => {
  const S = solve(0, 0, 0.12), r = S.analyze({ alpha: 16, Re: 3e6 });
  assert.ok(r.separated && r.Cl < r.ClInviscid);
});

test("control points round-trip through CST weights", () => {
  const w = [0.17, 0.15, 0.16, 0.14, 0.15, 0.14];
  A.handlesToWeights(A.weightsToHandles(w)).forEach((v, i) => assert.ok(Math.abs(v - w[i]) < 1e-12));
});

test("Selig export can be read back", () => {
  const w = A.nacaWeights(0.02, 0.4, 0.12), dat = A.toSelig(w.upper, w.lower, "T");
  const back = A.parseDat(dat);
  for (const x of [0.1, 0.3, 0.6, 0.9]) assert.ok(Math.abs(A.cstY(back.upper, x) - A.cstY(w.upper, x)) < 5e-4);
});
