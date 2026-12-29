// Turns what the network returns into what the page shows. No DOM here, so it can be tested.

/** Scores to shares that add up to 1. */
export function shares(scores) {
  const top = Math.max(...scores);
  const e = Array.from(scores, (s) => Math.exp(s - top));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / sum);
}

/** Whole percentages. Never says 100 % or 0 % when it is not exactly that. */
export function percent(share) {
  const p = Math.round(share * 100);
  if (p === 100 && share < 1) return "99 %";
  if (p === 0 && share > 0) return "<1 %";
  return `${p} %`;
}

/** How much each patch speaks for species `k` rather than for the others: 0 to 1. */
export function evidenceFor(evidence, k, side, count) {
  const cells = side * side;
  const lead = new Float32Array(cells);
  let most = 1e-6;
  for (let i = 0; i < cells; i++) {
    let others = 0;
    for (let c = 0; c < count; c++) if (c !== k) others += evidence[c * cells + i];
    lead[i] = Math.max(0, evidence[k * cells + i] - others / (count - 1));
    most = Math.max(most, lead[i]);
  }
  return lead.map((v) => v / most);
}

/** The sentence above the leaves. */
export function verdict(values, species) {
  const order = values.map((_, i) => i).sort((a, b) => values[b] - values[a]);
  const [first, second] = order;
  if (values[first] >= 0.8) return { title: species[first].name, detail: species[first].latin, latin: true, first };
  if (values[first] >= 0.45) {
    return { title: `Probably ${lower(species[first].name)}`, detail: `It could also be ${lower(species[second].name)}`, first };
  }
  return { title: "Not sure", detail: `Closest: ${lower(species[first].name)}, then ${lower(species[second].name)}`, first };
}

const lower = (name) => name.toLowerCase();

/** Keep a square inside the picture. All values share one unit. */
export function fit({ x, y, side }, box, least) {
  const s = Math.min(Math.max(side, least), box.w, box.h);
  return {
    side: s,
    x: Math.min(Math.max(x, box.x), box.x + box.w - s),
    y: Math.min(Math.max(y, box.y), box.y + box.h - s),
  };
}
