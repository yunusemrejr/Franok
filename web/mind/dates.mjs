// Calendar questions: weekday of a date, days between dates, a date n days/weeks/months after another,
// leap years and age from a birth year. dateSolver(ctx) returns { kind, answer, text, steps, confidence } or null.
// ctx comes from solve.mjs: { w0 (folded text, spelled numbers as digits, apostrophe suffixes removed), L, now }.

const MONTHS_EN = ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november', 'december'];
const MONTHS_TR = ['Ocak', 'Şubat', 'Mart', 'Nisan', 'Mayıs', 'Haziran', 'Temmuz', 'Ağustos', 'Eylül', 'Ekim', 'Kasım', 'Aralık'];
const MONTH_KEYS_TR = ['ocak', 'subat', 'mart', 'nisan', 'mayis', 'haziran', 'temmuz', 'agustos', 'eylul', 'ekim', 'kasim', 'aralik'];
const DAYS_EN = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
const DAYS_TR = ['Pazar', 'Pazartesi', 'Salı', 'Çarşamba', 'Perşembe', 'Cuma', 'Cumartesi'];
const MONTH_RE = String.raw`(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec|ocak|subat|mart|nisan|mayis|haziran|temmuz|agustos|eylul|ekim|kasim|aralik)\w{0,3}`;
const T = (L, en, tr) => (L === 'tr' ? tr : en);

function monthIndex(tok) {
  const i = MONTHS_EN.findIndex((m) => m === tok || (tok.length >= 3 && m.startsWith(tok.slice(0, 3)) && /^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)/.test(tok) && m.startsWith(tok)));
  if (i >= 0) return i;
  return MONTH_KEYS_TR.findIndex((m) => tok.startsWith(m));
}

const MS_DAY = 86400000;
const utc = (y, m, d) => {
  const t = new Date(0);
  t.setUTCFullYear(y, m, d);
  t.setUTCHours(0, 0, 0, 0);
  return t;
};
const daysIn = (y, m) => utc(y, m + 1, 0).getUTCDate();
const isLeap = (y) => (y % 4 === 0 && y % 100 !== 0) || y % 400 === 0;
const valid = (y, m, d) => y >= 1 && y <= 9999 && m >= 0 && m < 12 && d >= 1 && d <= daysIn(y, m);

// Dates written out in the text, in order, each { date, start, end }.
function findDates(s, L) {
  const found = [];
  const taken = (a, b) => found.some((f) => a < f.end && b > f.start);
  const add = (m, y, mo, d) => {
    const start = m.index, end = start + m[0].length;
    if (!valid(y, mo, d) || taken(start, end)) return;
    found.push({ date: utc(y, mo, d), start, end });
  };
  for (const m of s.matchAll(/\b(\d{4})-(\d{1,2})-(\d{1,2})\b/g)) add(m, +m[1], m[2] - 1, +m[3]);
  for (const m of s.matchAll(/\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b/g)) add(m, +m[3], m[2] - 1, +m[1]);
  for (const m of s.matchAll(/\b(\d{1,2})\/(\d{1,2})\/(\d{4})\b/g)) if (L === 'tr' || +m[1] > 12) add(m, +m[3], m[2] - 1, +m[1]);
  for (const m of s.matchAll(new RegExp(String.raw`\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?${MONTH_RE}\s*,?\s*(\d{4})\b`, 'g'))) {
    const mo = monthIndex(m[2]);
    if (mo >= 0) add(m, +m[3], mo, +m[1]);
  }
  for (const m of s.matchAll(new RegExp(String.raw`\b${MONTH_RE}\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(\d{4})\b`, 'g'))) {
    const mo = monthIndex(m[1]);
    if (mo >= 0) add(m, +m[3], mo, +m[2]);
  }
  return found.sort((a, b) => a.start - b.start);
}

const dayName = (d, L) => (L === 'tr' ? DAYS_TR : DAYS_EN)[d.getUTCDay()];
function show(d, L, withDay = true) {
  const y = d.getUTCFullYear(), m = d.getUTCMonth(), day = d.getUTCDate();
  const name = dayName(d, L);
  if (L === 'tr') return `${day} ${MONTHS_TR[m]} ${y}${withDay ? ` ${name}` : ''}`;
  const month = MONTHS_EN[m][0].toUpperCase() + MONTHS_EN[m].slice(1);
  return `${withDay ? `${name}, ` : ''}${month} ${day}, ${y}`;
}
const todayOf = (now) => utc(now.getFullYear(), now.getMonth(), now.getDate());
const plural = (n, one, many) => (Math.abs(n) === 1 ? one : many);

function addMonths(d, k) {
  const total = d.getUTCFullYear() * 12 + d.getUTCMonth() + k;
  const y = Math.floor(total / 12), m = total - y * 12;
  return utc(y, m, Math.min(d.getUTCDate(), daysIn(y, m)));
}

const WORD_TODAY = /\b(?:today|now|bugun\w*|simdi\w*)\b/;
const UNIT = { day: 'day', days: 'day', week: 'week', weeks: 'week', month: 'month', months: 'month', year: 'year', years: 'year', gun: 'day', hafta: 'week', ay: 'month', yil: 'year' };


// ---------------------------------------------------------------- hypothetical weekdays ("if today is Monday ...")

const DAY_KEYS = [['sunday', 0], ['monday', 1], ['tuesday', 2], ['wednesday', 3], ['thursday', 4], ['friday', 5], ['saturday', 6],
  ['pazartesi', 1], ['cumartesi', 6], ['pazar', 0], ['sali', 2], ['carsamba', 3], ['persembe', 4], ['cuma', 5]];
const DAY_RE = String.raw`(sunday|monday|tuesday|wednesday|thursday|friday|saturday|pazartesi|cumartesi|pazar|sali|carsamba|persembe|cuma)\w*`;
const dayIndex = (word) => DAY_KEYS.find(([k]) => word.startsWith(k))[1];
const mod7 = (n) => ((n % 7) + 7) % 7;

// When the message says which weekday today (or yesterday/tomorrow) is, the answer is weekday arithmetic from that
// statement and never the real calendar. Returns the answer, null (unsure), or undefined when no weekday is stated.
function hypotheticalWeekday(s, L) {
  // numbering scheme such as "Monday=1 through Sunday=7"
  const scheme = [...s.matchAll(new RegExp(`${DAY_RE}\\s*=\\s*(\\d)`, 'g'))];
  const rest = s.replace(new RegExp(`${DAY_RE}\\s*=\\s*\\d`, 'g'), ' ');
  const anchorM = rest.match(new RegExp(String.raw`\b(today|yesterday|tomorrow)\s+(?:is|was|will be|=)\s+${DAY_RE}|\b(?:it is|it's|its)\s+${DAY_RE}\s+today\b|\b(bugun|dun|yarin)\s+(?:gunlerden\s+)?${DAY_RE}`));
  if (!anchorM) return undefined;
  const anchorWord = anchorM[1] ?? (anchorM[3] ? 'today' : anchorM[4]);
  const rel = { today: 0, bugun: 0, yesterday: -1, dun: -1, tomorrow: 1, yarin: 1 }[anchorWord];
  const todayIdx = mod7(dayIndex(anchorM[2] ?? anchorM[3] ?? anchorM[5]) - rel);
  const after = rest.replace(anchorM[0], ' ');
  if (!/\bwhat\b|\bwhich\b|\bhangi\b|\bkacinci\b|\bnumara\w*/.test(after)) return null;
  let offset = null, label = null;
  const n = after.match(/\b(\d{1,4})\s+(days?|weeks?)\s+(from now|from today|later|after today|ahead|after that|from then)\b/) ?? after.match(/\b(in)\s+(\d{1,4})\s+(days?|weeks?)\b/) ?? after.match(/\b(\d{1,4})\s+(gun|hafta)\s+sonra\b/);
  const b = after.match(/\b(\d{1,4})\s+(days?|weeks?)\s+(ago|before|earlier)\b/) ?? after.match(/\b(\d{1,4})\s+(gun|hafta)\s+once\b/);
  if (n && b) return null;
  if (n || b) {
    const m = (n ?? b).filter((x) => x !== 'in');
    const unitTr = /^(?:week|hafta)/.test(m[2]) ? 'hafta' : 'gün';
    offset = (n ? 1 : -1) * +m[1] * (unitTr === 'hafta' ? 7 : 1);
    label = n ? T(L, `in ${m[1]} ${m[2]}`, `${m[1]} ${unitTr} sonra`) : T(L, `${m[1]} ${m[2]} ago`, `${m[1]} ${unitTr} önce`);
  } else {
    const w = after.match(/\b(tomorrow|yesterday|today|yarin|dun|bugun)\b/);
    if (!w) return null;
    offset = { tomorrow: 1, yarin: 1, yesterday: -1, dun: -1, today: 0, bugun: 0 }[w[1]];
    if (offset === rel) return null; // the question restates the anchor
    label = { 1: T(L, 'Tomorrow', 'Yarın'), '-1': T(L, 'Yesterday', 'Dün'), 0: T(L, 'Today', 'Bugün') }[offset];
  }
  const targetIdx = mod7(todayIdx + offset);
  const names = L === 'tr' ? DAYS_TR : DAYS_EN;
  let number = null;
  if (scheme.length) {
    const base = dayIndex(scheme[0][1]), n0 = +scheme[0][2];
    if (scheme.length > 1 && mod7(dayIndex(scheme[1][1]) - base) + n0 !== +scheme[1][2]) return null;
    number = mod7(targetIdx - base) + n0;
  }
  const wantsNumber = /\b(?:day number|number of the day|which number|what number)\b|\bnumara\w*|\bkacinci gun\b|\bsayi\w*/.test(after);
  if (wantsNumber && number === null) return null;
  const lower = (x) => (L === 'tr' ? x.toLocaleLowerCase('tr') : x);
  const todayName = names[todayIdx], targetName = names[targetIdx];
  const arith = offset === 0 ? '' : T(L, `${todayName} ${offset > 0 ? '+' : '−'} ${Math.abs(offset)} ${Math.abs(offset) === 1 ? 'day' : 'days'}${Math.abs(offset) >= 7 ? `: ${Math.abs(offset)} mod 7 = ${mod7(Math.abs(offset))}, so ${offset > 0 ? 'forward' : 'back'} ${mod7(Math.abs(offset))}` : ''}.`,
    `${todayName} ${offset > 0 ? '+' : '−'} ${Math.abs(offset)} gün${Math.abs(offset) >= 7 ? `: ${Math.abs(offset)} mod 7 = ${mod7(Math.abs(offset))}, yani ${offset > 0 ? 'ileri' : 'geri'} ${mod7(Math.abs(offset))}` : ''}.`);
  const isNumber = wantsNumber && number !== null;
  const answer = isNumber ? String(number) : targetName;
  const text = isNumber ? T(L, `It is day ${number} (${targetName}).`, `${number}. gün (${lower(targetName)}).`)
    : /^(?:Tomorrow|Yesterday|Today|Yarın|Dün|Bugün)$/.test(label) ? T(L, `${label} ${offset < 0 ? 'was' : 'is'} ${targetName}.`, `${label} ${lower(targetName)}.`)
      : T(L, `${offset >= 0 ? 'It will be' : 'It was'} ${targetName} ${label}.`, `${label} ${lower(targetName)} olur.`);
  const steps = arith ? [T(L, `Today is ${todayName}.`, `Bugün ${lower(todayName)}.`), arith] : [];
  steps.push(isNumber ? T(L, `So it is ${targetName}, number ${number} in that scheme.`, `Yani ${lower(targetName)}, bu numaralamada ${number}.`) : T(L, `So it is ${targetName}.`, `Yani ${lower(targetName)}.`));
  return { kind: 'date', answer, text, steps, confidence: 0.95 };
}

export function dateSolver(ctx) {
  const { w0: s, L, now } = ctx;
  const hypo = hypotheticalWeekday(s, L);
  if (hypo !== undefined) return hypo;
  if (!/\d{4}|today|tomorrow|yesterday|bugun|yarin|dun\b|simdi|\bnow\b|\bago\b|leap|artik|doğ|dog|born|\bgun|day|week|hafta|\bage\b|old|yas/.test(s)) return null;
  if (/\bzone\b|\bdilimi\b/.test(s)) return null;
  const dates = findDates(s, L);
  const today = todayOf(now);

  // leap year
  if (/\bleap\s+year|artik\s+yil/.test(s)) {
    const m = s.match(/\b(\d{4})\b/);
    if (!m || dates.length || /between|arasinda|how many|kac/.test(s)) return null;
    const y = +m[1];
    const leap = isLeap(y);
    const rule = T(L, `${y} ${y % 400 === 0 ? 'is divisible by 400' : y % 100 === 0 ? 'is divisible by 100 but not by 400' : y % 4 === 0 ? 'is divisible by 4 and not by 100' : 'is not divisible by 4'}.`,
      `${y} ${y % 400 === 0 ? '400\'e tam bölünür' : y % 100 === 0 ? '100\'e bölünür ama 400\'e bölünmez' : y % 4 === 0 ? '4\'e bölünür, 100\'e bölünmez' : '4\'e bölünmez'}.`);
    return {
      kind: 'date', answer: leap ? T(L, 'Yes', 'Evet') : T(L, 'No', 'Hayır'),
      text: leap ? T(L, `Yes, ${y} is a leap year (February has 29 days).`, `Evet, ${y} artık yıldır (Şubat 29 gün çeker).`) : T(L, `No, ${y} is not a leap year.`, `Hayır, ${y} artık yıl değildir.`),
      steps: [rule], confidence: 1,
    };
  }

  // age from a birth year or date
  if (/\b(?:born|doğ|dog)\w*|dogum\w*|dogdu\w*/.test(s) && /\b(?:old|age)\b|yas\w*/.test(s)) {
    if (dates.length === 1 && dates[0].date <= today) {
      const b = dates[0].date;
      let age = today.getUTCFullYear() - b.getUTCFullYear();
      if (today.getUTCMonth() < b.getUTCMonth() || (today.getUTCMonth() === b.getUTCMonth() && today.getUTCDate() < b.getUTCDate())) age--;
      return {
        kind: 'date', answer: String(age), text: T(L, `Born ${show(b, 'en', false)}, the age today is ${age}.`, `${show(b, 'tr', false)} doğumlu biri bugün ${age} yaşındadır.`),
        steps: [T(L, `From ${show(b, 'en', false)} to ${show(today, 'en', false)} is ${age} full years.`, `${show(b, 'tr', false)} ile ${show(today, 'tr', false)} arası ${age} tam yıl.`)], confidence: 0.95,
      };
    }
    const years = [...s.matchAll(/\b(1[0-9]{3}|20[0-9]{2})\b/g)];
    if (dates.length === 0 && years.length === 1) {
      const y = +years[0][1], cy = now.getFullYear();
      if (y > cy) return null;
      const age = cy - y;
      return {
        kind: 'date', answer: String(age),
        text: T(L, `Born in ${y}, the age is ${age} (or ${Math.max(age - 1, 0)} if the birthday has not come yet this year).`, `${y} doğumlu biri ${age} yaşındadır (doğum günü henüz gelmediyse ${Math.max(age - 1, 0)}).`),
        steps: [`${cy} − ${y} = ${age}`], confidence: 0.9,
      };
    }
    return null;
  }

  // a date n units after/before a date or today
  const off = s.match(/\b(\d{1,5})\s*(days?|weeks?|months?|years?|gun|hafta|ay|yil)\b\s*(?:from|after|later|before|ago|sonra\w*|once\w*|evvel)?/);
  const dir = off && s.match(/\b(after|from|later|sonra\w*)\b/) ? 1 : off && s.match(/\b(before|ago|once\w*|evvel)\b/) ? -1 : 0;
  const asks = /\bwhat\b|\bwhich\b|\bdate\b|\bwhen\b|hangi|tarih|ne zaman/.test(s) && !/\bhow (?:many|long)\b|\bkac\b|kactir|kaci\b|\bkalan\b/.test(s);
  if (off && dir && (asks || (!dates.length && /\bfrom (?:today|now)\b|\bbugunden\b/.test(s))) && dates.length <= 1) {
    const unit = UNIT[off[2]] ?? UNIT[off[2].replace(/s$/, '')];
    if (!unit) return null;
    const n = +off[1] * dir;
    let base = dates.length ? dates[0].date : today;
    if (!dates.length && !WORD_TODAY.test(s) && !/\bago\b|\bfrom now\b|\blater\b|\bsonra\b|\bonce\b/.test(s)) return null;
    const target = unit === 'day' ? new Date(base.getTime() + n * MS_DAY) : unit === 'week' ? new Date(base.getTime() + 7 * n * MS_DAY) : addMonths(base, unit === 'year' ? 12 * n : n);
    if (target.getUTCFullYear() < 1 || target.getUTCFullYear() > 9999) return null;
    const how = `${Math.abs(n)} ${plural(Math.abs(n), unit, `${unit}s`)}`;
    const howTr = `${Math.abs(n)} ${{ day: 'gün', week: 'hafta', month: 'ay', year: 'yıl' }[unit]}`;
    const from = dates.length ? show(base, L, false) : T(L, `today (${show(base, 'en', false)})`, `bugün (${show(base, 'tr', false)})`);
    return {
      kind: 'date', answer: show(target, L),
      text: T(L, `That is ${show(target, 'en')}.`, `${show(target, 'tr')}.`),
      steps: [T(L, `${how} ${dir > 0 ? 'after' : 'before'} ${from}.`, `${from} tarihinden ${howTr} ${dir > 0 ? 'sonra' : 'önce'}.`)], confidence: dates.length || WORD_TODAY.test(s) ? 0.95 : 0.9,
    };
  }

  // tomorrow / yesterday / today
  if (dates.length === 0) {
    const rel = s.match(/\b(tomorrow|yesterday|today|yarin|dun|bugun)\b/);
    if (rel && /\bwhat (?:day|date)\b|\bwhich (?:day|date)\b|hangi (?:gun|tarih)|ayin kaci|gunlerden ne|gun\b.*\bne\b/.test(s)) {
      const k = { tomorrow: 1, yarin: 1, yesterday: -1, dun: -1, today: 0, bugun: 0 }[rel[1]];
      const d = new Date(today.getTime() + k * MS_DAY);
      const word = { 1: T(L, 'Tomorrow', 'Yarın'), '-1': T(L, 'Yesterday', 'Dün'), 0: T(L, 'Today', 'Bugün') }[k];
      return { kind: 'date', answer: show(d, L), text: T(L, `${word} is ${show(d, 'en')}.`, `${word} ${show(d, 'tr')}.`), steps: [], confidence: 0.9 };
    }
    if (/\bwhat day (?:is it|of the week is it)\b|\bwhich day is it\b|bugun gunlerden|bugun hangi gun/.test(s)) {
      return { kind: 'date', answer: dayName(today, L), text: T(L, `Today is ${show(today, 'en')}.`, `Bugün ${show(today, 'tr')}.`), steps: [], confidence: 0.9 };
    }
    return null;
  }

  // weekday of a date
  if (dates.length === 1 && /day of the week|\bwhat day\b|\bwhich day\b|\bweekday\b|hangi gun|hangi gune|gunune|ne gunu|haftanin kacinci|gunlerden ne/.test(s) && !/\bhow (?:many|long)\b|kac gun/.test(s)) {
    const d = dates[0].date;
    const past = d < today;
    const verb = d.getTime() === today.getTime() ? '' : past ? 'was' : 'is';
    return {
      kind: 'date', answer: dayName(d, L),
      text: T(L, `${show(d, 'en', false)} ${verb || 'is'} a ${dayName(d, 'en')}.`.replace(/ a ([AEIOU])/, ' an $1'), `${show(d, 'tr', false)} ${dayName(d, 'tr')} gününe denk gelir.`),
      steps: [T(L, `Counting the days from a known date (using the Gregorian calendar) gives ${dayName(d, 'en')}.`, `Miladi takvimde günler sayıldığında ${dayName(d, 'tr')} çıkar.`)], confidence: 0.97,
    };
  }

  // days between two dates (or from/to today)
  const asksCount = /\bhow many\b|\bhow long\b|\bdays? (?:between|until|till|since|from|to)\b|\bbetween\b|kac gun|kac hafta|arasinda|kalan|kaldi|gecti|gecen|fark/.test(s);
  if (asksCount && (dates.length === 2 || (dates.length === 1 && /until|till|since|kaldi|kalan|gecti|gecen|from today|to today|bugun/.test(s)))) {
    let a, b;
    if (dates.length === 2) [a, b] = [dates[0].date, dates[1].date];
    else if (/since|gecti|gecen/.test(s)) [a, b] = [dates[0].date, today];
    else [a, b] = [today, dates[0].date];
    const diff = Math.round((b.getTime() - a.getTime()) / MS_DAY);
    const abs = Math.abs(diff);
    const wantsWeeks = /\bweeks?\b|\bhafta/.test(s) && !/\bdays?\b|\bgun/.test(s.replace(/how many weeks/, ''));
    const wk = Math.floor(abs / 7), rest = abs % 7;
    const detail = abs >= 7 ? T(L, ` (${wk} ${plural(wk, 'week', 'weeks')}${rest ? ` and ${rest} ${plural(rest, 'day', 'days')}` : ''})`, ` (${wk} hafta${rest ? ` ${rest} gün` : ''})`) : '';
    const rangeEn = `${show(a, 'en', false)} to ${show(b, 'en', false)}`;
    if (wantsWeeks) {
      const exact = abs / 7;
      const txt = Number.isInteger(exact) ? String(exact) : exact.toFixed(2).replace(/\.?0+$/, '');
      return { kind: 'date', answer: txt, text: T(L, `${txt} weeks (${abs} days).`, `${L === 'tr' ? txt.replace('.', ',') : txt} hafta (${abs} gün).`), steps: [T(L, `From ${rangeEn}: ${abs} days.`, `${show(a, 'tr', false)} ile ${show(b, 'tr', false)} arası ${abs} gün.`)], confidence: 0.93 };
    }
    return {
      kind: 'date', answer: String(abs),
      text: T(L, `${abs} ${plural(abs, 'day', 'days')}${detail}${diff < 0 && dates.length === 1 ? ' ago' : ''}.`, `${abs} gün${detail}${diff < 0 && dates.length === 1 ? ' önce' : ''}.`),
      steps: [T(L, `From ${rangeEn}: ${abs} days${diff < 0 && dates.length === 2 ? ' (the second date is earlier)' : ''}.`, `${show(a, 'tr', false)} ile ${show(b, 'tr', false)} arası ${abs} gün${diff < 0 && dates.length === 2 ? ' (ikinci tarih daha önce)' : ''}.`)],
      confidence: 0.95,
    };
  }
  return null;
}
