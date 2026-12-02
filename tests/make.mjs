// Pure-logic tests for the makers: node tests/make.mjs
import assert from 'node:assert/strict';
import { build, describe, designDocument, PALETTES, TONES, FORMS, FORM_RATIO, DIRECTIONS, contrast, chartViews, fmtDuration, wholeWords } from '../web/make.mjs';
import * as cv from '../web/convert.mjs';

let n = 0;
const ok = (name, fn) => {
  try { fn(); n++; } catch (e) { console.error(`FAIL ${name}\n`, e.message); process.exitCode = 1; }
};

// spec: [[text, tag], ...]; value segments are split into one piece per character, as the tokenizer does for digits
function msg(spec) {
  const pieces = [];
  const pick = [];
  for (const [text, tag] of spec) {
    if (tag === 'value') for (const ch of text) { pieces.push(ch); pick.push(tag); }
    else { pieces.push(text); pick.push(tag); }
  }
  return { text: pieces.join(''), pieces, pick };
}

// ---- chart
ok('chart label-first', () => {
  const m = build('chart', { lang: 'en', ...msg([['Drinks sold', 'topic'], [': tea', 'label'], [' 12', 'value'], [', coffee', 'label'], [' 30', 'value'], [', juice', 'label'], [' 7', 'value']]) });
  assert.deepEqual(m.rows, [{ label: 'tea', value: 12 }, { label: 'coffee', value: 30 }, { label: 'juice', value: 7 }]);
  assert.equal(m.title, 'Drinks sold');
  assert.equal(m.kind, 'chart');
  assert.equal(m.view, 'bar');
  assert.equal(describe(m, 'en'), 'Chart (Drinks sold): tea 12, coffee 30, juice 7');
});
ok('chart number-first', () => {
  const m = build('chart', { lang: 'en', ...msg([['12', 'value'], [' tea', 'label'], [',', 'none'], [' 30', 'value'], [' coffee', 'label']]) });
  assert.deepEqual(m.rows, [{ label: 'tea', value: 12 }, { label: 'coffee', value: 30 }]);
  const loose = build('chart', { lang: 'en', ...msg([['tea', 'label'], [' 12', 'value'], [', 30', 'value']]) });
  assert.equal(loose, null);
});
ok('chart en thousands and decimals', () => {
  const m = build('chart', { lang: 'en', ...msg([['rent', 'label'], [' 1,250.5', 'value'], [' food', 'label'], [' -40', 'value']]) });
  assert.deepEqual(m.rows.map((r) => r.value), [1250.5, -40]);
});
ok('chart tr thousands and decimals', () => {
  const m = build('chart', { lang: 'tr', ...msg([['kira', 'label'], [' 1.250,5', 'value'], [' market', 'label'], [' 2,5', 'value']]) });
  assert.deepEqual(m.rows.map((r) => r.value), [1250.5, 2.5]);
});
ok('chart percent makes a donut when it adds up', () => {
  const m = build('chart', { lang: 'en', ...msg([['a', 'label'], [' 60%', 'value'], [' b', 'label'], [' 40%', 'value']]) });
  assert.equal(m.unit, '%');
  assert.equal(m.view, 'donut');
});
ok('chart ordered labels give a line', () => {
  const m = build('chart', { lang: 'en', ...msg([['Jan', 'label'], [' 3', 'value'], [' Feb', 'label'], [' 5', 'value'], [' Mar', 'label'], [' 9', 'value']]) });
  assert.equal(m.view, 'line');
  const y = build('chart', { lang: 'tr', ...msg([['2021', 'label'], [' 3', 'value'], [' 2022', 'label'], [' 5', 'value'], [' 2023', 'label'], [' 9', 'value']]) });
  assert.equal(y.view, 'line');
});
ok('chart unpaired labels are dropped, numbers never invented', () => {
  const m = build('chart', { lang: 'en', ...msg([['x', 'label'], [',', 'none'], [' tea', 'label'], [' 12', 'value'], [' coffee', 'label'], [' 30', 'value'], [' lonely', 'label']]) });
  assert.deepEqual(m.rows, [{ label: 'tea', value: 12 }, { label: 'coffee', value: 30 }]);
});
ok('chart under two pairs is null', () => {
  assert.equal(build('chart', { lang: 'en', ...msg([['tea', 'label'], [' 12', 'value'], [' coffee', 'label']]) }), null);
  assert.equal(build('chart', { lang: 'en', ...msg([['hello', 'none']]) }), null);
});
ok('chart views', () => {
  assert.deepEqual(chartViews({ rows: [{ value: 1 }, { value: 2 }] }), ['bar', 'donut', 'table']);
  assert.deepEqual(chartViews({ rows: [{ value: 1 }, { value: -2 }, { value: 3 }] }), ['bar', 'line', 'table']);
});

// ---- convert
const P = (t, l) => cv.parse(t, l);
ok('convert parse EN', () => {
  assert.deepEqual(P('5 km to miles', 'en'), { value: 5, from: 'km', to: 'mi', result: 3.10685596119, category: 'length' });
  assert.equal(P('100 F in C', 'en').result, 37.7777777778);
  assert.equal(P('how many minutes is 3 hours', 'en').result, 180);
  assert.equal(P('12 in to cm', 'en').result, 30.48);
  assert.equal(P('-40 c to f', 'en').result, -40);
  assert.equal(P('60 miles per hour in kmh', 'en').to, 'kmh');
});
ok('convert parse TR', () => {
  assert.equal(P('3 saat kaç dakika', 'tr').result, 180);
  assert.equal(P('12 inç kaç cm', 'tr').result, 30.48);
  assert.equal(P('2,5 litre kaç ml', 'tr').result, 2500);
  assert.equal(P('5 KİLOMETRE kaç mil', 'tr').to, 'mi');
  assert.equal(P('1.250 gram kaç kilo', 'tr').result, 1.25);
});
ok('convert table checks', () => {
  assert.equal(cv.convert(0.1 + 0.2, 'm', 'm'), 0.3);
  assert.equal(cv.convert(0, 'c', 'f'), 32);
  assert.equal(cv.convert(212, 'f', 'c'), 100);
  assert.equal(cv.convert(0, 'c', 'k'), 273.15);
  assert.equal(cv.convert(1, 'gb', 'mb'), 1000);
  assert.equal(cv.convert(1, 'h', 's'), 3600);
  assert.equal(cv.convert(1, 'kmh', 'mps'), 0.277777777778);
  assert.ok(Number.isNaN(cv.convert(1, 'm', 'kg')));
});
ok('convert rejects', () => {
  assert.equal(P('5 km to kg', 'en'), null);
  assert.equal(P('hello there', 'en'), null);
  assert.equal(P('5 km', 'en'), null);
  assert.equal(build('convert', { lang: 'en', text: 'nothing here', pieces: ['nothing here'], pick: ['none'] }), null);
});
ok('convert numbers', () => {
  assert.equal(cv.parseNumber('1.250,5', 'tr'), 1250.5);
  assert.equal(cv.parseNumber('1,250.5', 'en'), 1250.5);
  assert.equal(cv.parseNumber('1.250', 'tr'), 1250);
  assert.equal(cv.parseNumber('2,5', 'en'), 2.5);
  assert.equal(cv.parseNumber('3.5', 'tr'), 3.5);
  assert.ok(Number.isNaN(cv.parseNumber('1,2,3x', 'en')));
  assert.equal(cv.formatNumber(1234.5678, 'en'), '1,234.57');
  assert.equal(cv.formatNumber(1234.5678, 'tr'), '1.234,57');
  assert.equal(cv.formatNumber(0.30000000000000004, 'en'), '0.3');
});
ok('convert build and describe', () => {
  const m = build('convert', { lang: 'en', text: '5 km to miles', pieces: ['5 km to miles'], pick: ['none'] });
  assert.equal(m.kind, 'convert');
  assert.equal(describe(m, 'en'), 'Conversion: 5 km = 3.1069 mi');
  const t = build('convert', { lang: 'tr', text: '2,5 litre kaç ml', pieces: ['2,5 litre kaç ml'], pick: ['none'] });
  assert.equal(describe(t, 'tr'), 'Dönüşüm: 2,5 L = 2.500 ml');
});

// ---- timer
const dur = (t, l) => cv.parseDuration(t, l);
ok('timer durations', () => {
  assert.equal(dur('5 minutes', 'en'), 300);
  assert.equal(dur('1 hour 20 min', 'en'), 4800);
  assert.equal(dur('90 saniye', 'tr'), 90);
  assert.equal(dur('10 dakikalık', 'tr'), 600);
  assert.equal(dur('set a timer for half an hour', 'en'), 1800);
  assert.equal(dur('bir saat 5 dakika', 'tr'), 3900);
  assert.equal(dur('no time here', 'en'), 0);
});
ok('timer build', () => {
  const m = build('timer', { lang: 'en', ...msg([['Timer for ', 'none'], ['tea', 'topic'], [' 5 minutes', 'none']]) });
  assert.deepEqual(m, { kind: 'timer', seconds: 300, label: 'tea', left: 300 });
  assert.equal(describe(m, 'en'), 'Timer: 5:00 (tea)');
  assert.equal(build('timer', { lang: 'en', text: 'hello', pieces: ['hello'], pick: ['none'] }), null);
  assert.equal(build('timer', { lang: 'en', text: '9999 hours', pieces: ['9999 hours'], pick: ['none'] }), null);
  assert.equal(fmtDuration(3725), '1:02:05');
  assert.equal(fmtDuration(59.2), '1:00');
});

// ---- design
ok('design build', () => {
  const m = build('design', { lang: 'tr', tone: 'warm', ...msg([['İstanbul kahve molası', 'topic'], [' için afiş', 'none']]) });
  assert.equal(m.topic, 'İstanbul kahve molası');
  assert.equal(m.form, 'poster');
  assert.equal(m.tone, 'warm');
  assert.ok(m.variant >= 0 && m.variant < 6);
  const b = build('design', { lang: 'en', tone: 'nope', ...msg([['Make a banner for ', 'none'], ['spring sale', 'topic']]) });
  assert.equal(b.form, 'banner');
  assert.equal(b.tone, 'vivid');
  assert.equal(build('design', { lang: 'en', ...msg([['make something', 'none']]) }), null);
  assert.match(describe(m, 'tr'), /^Tasarım: Afiş, İstanbul kahve molası/);
});
ok('palettes', () => {
  for (const tone of TONES) {
    assert.equal(PALETTES[tone].length, 3, tone);
    for (const p of PALETTES[tone]) {
      assert.ok(contrast(p.ink, p.paper) >= 7, `${tone} ink ${p.ink} on ${p.paper}: ${contrast(p.ink, p.paper).toFixed(1)}`);
      assert.ok(contrast(p.a, p.paper) >= 1.6, `${tone} a ${p.a} on ${p.paper}: ${contrast(p.a, p.paper).toFixed(1)}`);
    }
  }
});
ok('export escapes and is self-contained', () => {
  const evil = '<img src=x onerror=alert(1)>';
  for (let variant = 0; variant < 6; variant++) {
    for (const form of FORMS) {
      const html = designDocument({ kind: 'design', topic: evil, tone: 'cool', form, variant, line: '</script><script>alert(2)</script>' }, 'en', '');
      assert.ok(!html.includes('<img src=x'), `${DIRECTIONS[variant]} ${form} leaks <img>`);
      assert.ok(!html.includes('</script><script>alert'), 'line leaks script');
      assert.ok(html.includes('&lt;img src=x onerror=alert(1)&gt;') || html.includes('&lt;IMG SRC=X ONERROR=ALERT(1)&gt;'), `${DIRECTIONS[variant]} ${form} lost the escaped topic`);
      assert.equal((html.match(/<script/g) || []).length, 1);
      assert.ok(!/(?:src|href)\s*=\s*["']?https?:/i.test(html) && !/url\((?!["']?data:)(?!#)/i.test(html.replace(/url\("data:[^"]*"\)/g, '').replace(/url\(data:[^)]*\)/g, '')), 'external request');
      assert.ok(html.includes("default-src 'none'"));
    }
  }
});
ok('uppercase follows the locale', () => {
  const tr = designDocument({ kind: 'design', topic: 'ışık iğne', tone: 'warm', form: 'poster', variant: 0 }, 'tr', '');
  assert.ok(tr.includes('IŞIK'), 'tr dotless');
  assert.ok(tr.includes('İĞNE'), 'tr dotted capital');
  const en = designDocument({ kind: 'design', topic: 'ice', tone: 'warm', form: 'poster', variant: 0 }, 'en', '');
  assert.ok(en.includes('ICE'));
});
ok('every direction and form renders', () => {
  for (let v = 0; v < 12; v++) for (const f of FORMS) for (const tone of TONES) {
    const html = designDocument({ kind: 'design', topic: 'a very long topic name that keeps going and going for sure', tone, form: f, variant: v }, 'en', '');
    assert.ok(html.includes(`--ar:${FORM_RATIO[f]}`));
  }
});
ok('a word tagged in part is read whole', () => {
  const pieces = ['Design', ' a', ' poster', ' for', ' a', ' j', 'azz', ' night', ':', ' te', 'a', ' 12'];
  const pick = ['none', 'none', 'none', 'none', 'none', 'none', 'topic', 'topic', 'none', 'label', 'none', 'value'];
  assert.deepEqual(wholeWords(pieces, pick), ['none', 'none', 'none', 'none', 'none', 'topic', 'topic', 'topic', 'none', 'label', 'label', 'value']);
  assert.deepEqual(wholeWords(['3', 'km', ' to', ' miles'], ['value', 'none', 'none', 'none']), ['value', 'none', 'none', 'none']);
});
ok('describe is total', () => {
  assert.equal(describe(null, 'en'), '');
});

console.log(`${n} checks passed${process.exitCode ? ', some FAILED' : ''}`);
