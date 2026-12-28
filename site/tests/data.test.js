"use strict";
// Guards the numbers the site shows against drift from the verified reports.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const ctx = { window: {} };
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "..", "data.js"), "utf8"), ctx);
const D = ctx.window.PAVANA_DATA;

const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");

test("withdrawn induced-drag results and gate score are not in the data", () => {
  for (const key of ["wingAlone", "wingAlonePerLift", "trim", "latest", "equalMoment", "gates", "convergence"]) {
    assert.strictEqual(D[key], undefined, key);
  }
});

test("withdrawn figures are not on the page", () => {
  for (const figure of [/7\.9%/, /10\.[45]%/, /11\.5%/, /12(\.0)?%/, /5\.9%/, /4\.5%/, /[78] of 8/, /we beat/i, /outperform/i]) {
    assert.doesNotMatch(html, figure);
  }
});

test("the page carries both correction notes", () => {
  assert.match(html, /Correction, 22 December 2026/);
  assert.match(html, /Correction, 21 December 2026/);
});

test("viscous chart shows no published airfoil", () => {
  assert.ok(!D.viscousFinest.some((r) => r.series === "reference"));
});

test("dataset totals 164,667 records", () => {
  assert.strictEqual(D.compiledRecords, 164667);
  const sourceTotal = D.dataset.reduce((sum, row) => sum + row.records, 0);
  assert.strictEqual(sourceTotal, D.compiledRecords);
  assert.strictEqual(D.model.trials, 218247);
  assert.strictEqual(D.model.trials + D.model.duplicateTrialsRemoved, 218248);
  assert.match(html, /complete wing trials after removing one repeated shape/);
  assert.doesNotMatch(html, /218,248 solver-measured wings/);
  assert.doesNotMatch(html, /0\.02%|the prediction is trusted|agree → confident/);
});
