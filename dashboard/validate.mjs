import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

const read = name => readFile(new URL(name, import.meta.url), 'utf8');
const data = JSON.parse(await read('data.json'));
assert.deepEqual(data.seeds, [7,17,27,37,47,57]);
assert.equal(data.records.length, 48);
assert.equal(Object.keys(data.traces).length, 24);
assert.equal(data.switches.length, 164);
assert.equal(new Set(data.records.map(r => `${r.seed}-${r.policy}-${r.multiplier}`)).size, 48);
for (const r of data.records) {
  assert.equal(r.arrivals, 10435);
  assert.equal(r.errors, 0);
  assert.equal(r.completed + r.drops, r.arrivals);
  assert(Math.abs(r.on_time / r.arrivals - r.attainment) < 1e-12);
  if (r.multiplier !== 8) continue;
  const samples = data.traces[`${r.seed}-${r.policy}`].samples;
  const last = samples.at(-1);
  assert.deepEqual([last[1],last[2],last[3],last[4],last[5],last[6]],
                   [0,r.arrivals,r.completed,r.completed,r.on_time,r.drops]);
  for (let i=1;i<samples.length;i++) {
    assert.equal(samples[i][0], samples[i-1][0]+1);
    for (const col of [2,3,4,5,6,7]) assert(samples[i][col] >= samples[i-1][col]);
  }
}
for (const aggregate of data.summary) {
  const selected = data.records.filter(r => r.policy === aggregate.policy && r.multiplier === aggregate.multiplier);
  assert.equal(selected.length, 6);
  const mean = selected.reduce((n,r)=>n+r.attainment*100,0)/6;
  assert(Math.abs(mean-aggregate.attainment_mean_pct)<1e-10);
}
const html = await read('index.html');
assert(/src="app\.js(?:\?[^"\s]*)?"/.test(html) && /href="styles\.css(?:\?[^"\s]*)?"/.test(html));
assert(!/https?:\/\//i.test((await read('styles.css'))));
console.log('Verified 48 records, 24 complete traces, 164 transitions, policy means and local assets.');
