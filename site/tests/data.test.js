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

test("trimmed design passes exactly 7 of 8 gates and fails the viscous gate", () => {
  assert.strictEqual(D.gates.length, 8);
  assert.strictEqual(D.gates.filter((g) => g.trimmed === "pass").length, 7);
  assert.strictEqual(D.gates[2].trimmed, "fail");
});

test("wing-alone design never shows an unmeasured gate as passed", () => {
  assert.strictEqual(D.gates.filter((g) => g.wing === "pass").length, 5);
  assert.strictEqual(D.gates.filter((g) => g.wing === "na").length, 3);
});

test("dataset totals 164,668 records", () => {
  assert.strictEqual(D.dataset.reduce((a, r) => a + r.records, 0), 164668);
});

test("finest-mesh wing-alone gain is 7.89%", () => {
  assert.ok(D.wingAlone.some((r) => r.value === 7.89 && r.label.includes("25×65")));
});

test("latest design passes 7 of 8 gates at 10.52%, with no viscous claim against the published airfoil", () => {
  assert.strictEqual(D.latest.gatesPassed, 7);
  assert.strictEqual(D.latest.trimmedFinest, 10.52);
  assert.strictEqual(D.latest.viscous, undefined);
  assert.ok(!D.viscousFinest.some((r) => r.series === "reference"));
});

test("equal-moment ranking: PAVANA leads at -10.4%, classics are behind the reference", () => {
  assert.strictEqual(D.equalMoment[0].value, -10.4);
  assert.ok(D.equalMoment.every((r) => r.value >= D.equalMoment[0].value));
  assert.ok(!D.equalMoment.some((r) => /0714|stock/i.test(r.label)), "unfinished rows must not be shown");
});
