import assert from "node:assert/strict";
import { test } from "node:test";
import { evidenceFor, fit, percent, shares, verdict } from "../demo/reading.js";

const species = [{ name: "Oak", latin: "Quercus" }, { name: "Elm", latin: "Ulmus" }, { name: "Pine", latin: "Pinus" }];

test("shares add up to 1 and keep the order, also with large scores", () => {
  const s = shares([1000, 999, -1000]);
  assert.ok(Math.abs(s.reduce((a, b) => a + b) - 1) < 1e-9);
  assert.ok(s[0] > s[1] && s[1] > s[2]);
});

test("percentages do not claim certainty", () => {
  assert.equal(percent(0.9996), "99 %");
  assert.equal(percent(0.0004), "<1 %");
  assert.equal(percent(0.425), "43 %");
});

test("the sentence is as sure as the network", () => {
  assert.equal(verdict([0.9, 0.06, 0.04], species).title, "Oak");
  assert.equal(verdict([0.5, 0.4, 0.1], species).title, "Probably oak");
  assert.deepEqual(verdict([0.3, 0.3, 0.4], species), { title: "Not sure", detail: "Closest: pine, then oak", first: 2 });
});

test("evidence is what sets a species apart, not what they all share", () => {
  // two patches, two species: patch 0 excites both, patch 1 only the first
  const map = evidenceFor([5, 4, 0, 0, 5, 0, 0, 0], 0, 2, 2);
  assert.deepEqual(Array.from(map), [0, 1, 0, 0]);
});

test("the square stays inside the photo", () => {
  const box = { x: 100, y: 0, w: 400, h: 300 };
  assert.deepEqual(fit({ x: -50, y: 290, side: 100 }, box, 50), { side: 100, x: 100, y: 200 });
  assert.deepEqual(fit({ x: 100, y: 0, side: 900 }, box, 50), { side: 300, x: 100, y: 0 });
});
