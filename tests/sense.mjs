import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createMeaningSearch, senseIds } from '../web/semantic.mjs';
import { retrieve } from '../web/session.mjs';

function dot(a, b) {
  let result = 0;
  for (let i = 0; i < a.length; i++) result += a[i] * b[i];
  return result;
}

function benchmark({ sets, vectors }) {
  const suites = Object.create(null);
  const total = { queries: 0, hybrid_top1: 0, meaning_top1: 0, lexical_top1: 0 };
  for (const [name, { docs, queries }] of Object.entries(sets)) {
    const turns = docs.map(text => ({ text }));
    const lookup = new Map(Object.entries(vectors));
    const encoder = { encode: text => lookup.get(text), score: (q, t) => dot(q, lookup.get(t.text)) };
    const counts = { ...total, queries: queries.length, hybrid_top1: 0, meaning_top1: 0, lexical_top1: 0 };
    for (const [query, gold, lang] of queries) {
      const q = encoder.encode(query);
      const meaning = turns.map((turn, index) => ({ index, score: encoder.score(q, turn) }))
        .sort((a, b) => b.score - a.score || b.index - a.index);
      counts.meaning_top1 += Number(meaning[0]?.index === gold);
      counts.hybrid_top1 += Number(retrieve(turns, query, turns.length, lang, encoder)[0]?.index === gold);
      counts.lexical_top1 += Number(retrieve(turns, query, turns.length, lang)[0]?.index === gold);
    }
    suites[name] = counts;
    for (const key of Object.keys(total)) total[key] += counts[key];
  }
  return { total, suites };
}

async function offlineTests() {
  const tokenizer = { encode: text => text === 'long' ? [1, ...new Array(170).fill(32)] :
    text.split(/\s+/).map(token => ({ bicycle: 16, bike: 16, key: 17, soup: 18, merhaba: 19 })[token] ?? 0) };
  let seed = 440;
  const random = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32) - 0.5;
  const table = Array.from({ length: 4 }, () => Array.from({ length: 8 }, random));
  const calls = [];
  const sense = async rows => {
    calls.push(rows);
    const vectors = new Float32Array(rows.length * 8), lang = new Float32Array(rows.length * 2);
    rows.forEach((ids, row) => {
      const sum = Array.from({ length: 8 }, (_, j) => ids.reduce((x, id) => x + table[id - 16][j], 0));
      const norm = Math.hypot(...sum) || 1;
      vectors.set(sum.map(value => value / norm), row * 8);
      lang.set(ids.includes(19) ? [0.1, 0.9] : ids.length ? [0.7, 0.3] : [0.5, 0.5], row * 2);
    });
    return { width: 8, vectors, lang };
  };
  const searcher = createMeaningSearch({ tokenizer, sense });
  const turns = [{ text: 'bicycle key' }, { text: 'soup' }];
  assert.deepEqual(await searcher.search([], 'bike'), []);
  assert.deepEqual(await searcher.search(turns, ' 	 '), []);
  assert.deepEqual(await searcher.search(turns, '!!!'), []);
  assert.equal(calls.length, 0);
  const hits = await searcher.search(turns, 'bike key', 1);
  assert.equal(hits.length, 1);
  assert.deepEqual(Object.keys(hits[0]).sort(), ['focus', 'index', 'lexical']);
  assert.equal(hits[0].index, 0);
  assert.equal(hits[0].focus, 'key');
  assert.ok(hits[0].lexical > 0);
  assert.deepEqual(calls, [[[16, 17], [16, 17], [18]]]);
  assert.deepEqual(await searcher.search(turns.map(x => ({ ...x })), 'ＢＩＫＥ key', 1), hits);
  assert.equal(await searcher.language('bicycle key'), 'en');
  assert.equal(calls.length, 1);
  assert.deepEqual(await Promise.all([searcher.language('  MERHABA '), searcher.language('merhaba')]), ['tr', 'tr']);
  assert.deepEqual(calls[1], [[19]]);
  assert.equal(await searcher.language('unknown'), null);
  assert.equal(await searcher.language(''), null);
  assert.deepEqual(calls[2], [[]]);
  assert.deepEqual(senseIds(tokenizer, '  ＢİＫＥ  '), [16]);
  assert.deepEqual(senseIds(tokenizer, 'long'), new Array(160).fill(32));
  let fail = true;
  const retry = createMeaningSearch({ tokenizer, sense: rows => fail ? Promise.reject(Error('not ready')) : sense(rows) });
  await assert.rejects(retry.search(turns, 'bike key'), /not ready/);
  fail = false;
  assert.equal((await retry.search(turns, 'bike key', 1))[0].index, 0);
  console.log('Sense search: ranks and shapes matches, shares cached vectors, retries failures, handles empty input');
}

if (process.argv[2] === '--benchmark') {
  const input = JSON.parse(fs.readFileSync(0, 'utf8'));
  console.log(JSON.stringify(benchmark(input)));
} else {
  await offlineTests();
}
