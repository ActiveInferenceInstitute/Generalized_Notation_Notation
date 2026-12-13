/* Pure two-state examples. Every probability is for the first state unless named. */
const channels = (() => {
  "use strict";
  function probability(x) {
    if (!Number.isFinite(x) || x < 0 || x > 1) throw new RangeError("Expected a probability");
    return x;
  }
  function condition(p, row) {
    const [a, b] = row.map(probability);
    const joint = probability(p) * a;
    const evidence = joint + (1 - p) * b;
    if (evidence === 0) throw new RangeError("Impossible observation");
    return { posterior: joint / evidence, evidence };
  }
  function term(x, y) {
    return x === 0 ? 0 : x * Math.log(x / y);
  }
  function divergence(q, p) {
    probability(q);
    probability(p);
    return term(q, p) + term(1 - q, 1 - p);
  }
  function observation(p, reading, q) {
    const outcomes = [[0.9, 0.2], [0.1, 0.8]].map(row => condition(p, row));
    const {posterior, evidence} = outcomes[reading];
    const surprise = -Math.log(evidence);
    const gap = divergence(q, posterior);
    const information = outcomes.reduce((sum, item) =>
      sum + item.evidence * divergence(item.posterior, p), 0);
    return {posterior, evidence, surprise, gap, freeEnergy: surprise + gap, information};
  }
  function control(p, reading) {
    const rows = [[0.6, 0.1], [0.3, 0.2], [0.1, 0.7]];
    const first = condition(p, rows[0]).posterior;
    const predicted = [0.9 * first + 0.4 * (1 - first), 0.2 * first + 0.7 * (1 - first)];
    return predicted.map(r => condition(r, rows[reading]).posterior);
  }
  function coupling(cold, warm) {
    // Bounds from the four nonnegative cells of each conditional two-by-two table.
    if (!(cold >= 0.4 && cold <= 0.6 && warm >= 0 && warm <= 0.2)) {
      throw new RangeError("Joint mass outside the admissible interval");
    }
    return condition(0.5, [cold, warm]).posterior;
  }
  function feedback(copies) {
    if (!Number.isInteger(copies) || copies < 0 || copies > 6) throw new RangeError("Invalid copy count");
    const odds = 4 * 2;
    const wrong = odds ** (1 + copies);
    return {correct: odds / (1 + odds), duplicated: wrong / (1 + wrong)};
  }
  function reverse(prior, start, steps) {
    if (!Number.isInteger(steps) || steps < 0 || steps > 20) throw new RangeError("Invalid iteration count");
    const a = condition(prior, [0.85, 0.25]).posterior;
    const b = condition(prior, [0.15, 0.75]).posterior;
    let state = probability(start);
    for (let i = 0; i < steps; i++) {
      const smooth = 0.85 * state + 0.25 * (1 - state);
      state = a * smooth + b * (1 - smooth);
    }
    return {state, rate: 0.6 * (a - b)};
  }
  return {condition, divergence, observation, control, coupling, feedback, reverse};
})();
if (typeof module !== "undefined") module.exports = channels;
