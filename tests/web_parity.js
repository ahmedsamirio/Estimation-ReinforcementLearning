// Replays games recorded by the Python engine in the web table's engine.
// Usage: node web_parity.js path/to/index.html < games.json
// Exits 1 at the first difference. Run by test_web_parity.py.
const fs = require('fs');
const assert = require('assert');

const html = fs.readFileSync(process.argv[2], 'utf8');
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const mod = { exports: {} };
new Function('module', source)(mod);
const E = mod.exports;

const plain = x => JSON.parse(JSON.stringify(x)); // also turns -0 into 0
let decisions = 0;
for (const g of JSON.parse(fs.readFileSync(0, 'utf8'))) {
  let dealt = 0;
  const game = new E.Game(1, E.RULES, null, g.dealer, () => g.deals[dealt++]);
  g.steps.forEach(([seat, legal, bot, action], i) => {
    const at = `game ${g.seed}, step ${i}, ${game.hand.phase}`;
    assert.strictEqual(game.current, seat, `${at}: seat to act`);
    assert.deepStrictEqual(game.legalActions().sort((a, b) => a - b), legal, `${at}: legal actions`);
    assert.strictEqual(E.heuristicBot.act(game.hand, seat), bot, `${at}: HeuristicBot`);
    game.step(action);
    decisions++;
  });
  assert.ok(game.done, `game ${g.seed}: should be over`);
  const log = game.handLog.map(h => [h.estimates, h.tricks, h.declarer, h.trump, h.multiplier, h.scores, h.passed]);
  assert.deepStrictEqual(plain(log), g.log, `game ${g.seed}: hand log`);
  assert.deepStrictEqual(plain(game.totals), g.totals, `game ${g.seed}: totals`);
}
console.log(decisions);
