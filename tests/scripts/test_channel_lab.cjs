// node --test tests/scripts/test_channel_lab.cjs
const test = require("node:test");
const assert = require("node:assert/strict");
const model = require("../../docs/development/channel_math.js");
const near = (x, y) => assert.ok(Math.abs(x - y) < 1e-12, x + " differs from " + y);

test("both observations satisfy the variational identity, including point beliefs", () => {
  for (let i = 1; i < 100; i++) {
    const p = i / 100;
    for (const [o, a, b] of [[0, 0.9, 0.2], [1, 0.1, 0.8]]) {
      for (const q of [0, .25, .5, .75, 1]) {
        const result = model.observation(p, o, q);
        const free = model.divergence(q, p) - q * Math.log(a) - (1 - q) * Math.log(b);
        near(result.freeEnergy, free);
        near(model.observation(p, o, result.posterior).gap, 0);
        assert.ok(result.information >= 0 && result.information <= Math.log(2));
      }
    }
  }
  near(model.observation(.5, 0, .5).posterior, 9/11);
  near(model.observation(.5, 1, .5).posterior, 1/9);
  assert.throws(() => model.condition(1, [0, .5]), RangeError);
  assert.throws(() => model.divergence(NaN, .5), RangeError);
});

test("path enumeration agrees on the full control grid and the sign changes at 1/15", () => {
  const rows = [[6,1],[3,2],[1,7]];
  for (let i=0; i<=300; i++) {
    for (const [o,[a,b]] of rows.entries()) {
      const [x,y] = model.control(i/300,o);
      for (const [v,u,w] of [[x,9,4],[y,2,7]]) {
        const left = (6*i*u + (300-i)*w)*a;
        const right = (6*i*(10-u) + (300-i)*(10-w))*b;
        near(v, left/(left+right));
      }
      if (i===20) near(x,y);
      else assert.equal(x>y,i>20);
    }
  }
  const [x,y] = model.control(.25,2);
  near(x,11/39);
  near(y,11/144);
});

test("sharp limits, conditional independence and infeasible joint mass", () => {
  near(model.coupling(.4,.2),2/3);
  near(model.coupling(.6,0),1);
  near(model.coupling(.48,.08),6/7);
  assert.throws(() => model.coupling(.39,.08),RangeError);
  assert.throws(() => model.coupling(.6,.201),RangeError);
});

test("a copied posterior adds no information given the full history", () => {
  for (let i=0; i<=6; i++) near(model.feedback(i).correct,8/9);
  near(model.feedback(1).duplicated,64/65);
});

test("stationarity and exact geometric decay from both endpoints", () => {
  for (const x of [0, .4, 1]) {
    for (let n=0; n<=10; n++) {
      const result = model.reverse(.4,x,n);
      near(result.rate,288/833);
      near(result.state,.4+(x-.4)*(288/833)**n);
    }
  }
});
