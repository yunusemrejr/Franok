// Typesets a reply: paragraphs, numbered steps, bullet lists and fenced code, with recalled words and the
// newest tokens marked. Offsets are kept so marks made on the raw text land on the right characters.
const step = /^\s*\d{1,2}[.)]\s+/, bullet = /^\s*[-*•]\s+/, fence = /^\s*```/;
const inlinePattern = /(\*\*[^*\n]+\*\*|`[^`\n]+`)/;

export function blocks(text) {
  const out = [];
  let at = 0, code = null, gap = false;
  for (const line of text.split('\n')) {
    const start = at, end = at + line.length;
    at = end + 1;
    if (fence.test(line)) {
      if (code) { out.push(code); code = null; }
      else code = { type: 'pre', items: [{ start: Math.min(at, text.length), end: Math.min(at, text.length) }] };
      gap = true;
      continue;
    }
    if (code) { code.items[0].end = end; continue; }
    if (!line.trim()) { gap = true; continue; }
    const lead = line.match(step) || line.match(bullet);
    const type = !lead ? 'p' : step.test(line) ? 'ol' : 'ul';
    const item = { start: start + (lead ? lead[0].length : 0), end };
    const last = out.at(-1);
    if (type !== 'p' && last?.type === type) last.items.push(item);
    else if (type === 'p' && last?.type === 'p' && !gap) last.items[0].end = end;
    else out.push({ type, items: [item] });
    gap = false;
  }
  if (code) out.push(code);
  return out;
}

function plain(parent, text, rich) {
  if (!rich) { parent.append(text); return; }
  for (const part of text.split(inlinePattern)) {
    if (part.startsWith('**') && part.length > 4) { const b = document.createElement('strong'); b.textContent = part.slice(2, -2); parent.append(b); }
    else if (part.startsWith('`') && part.length > 2 && part.slice(1, -1).trim()) { const c = document.createElement('code'); c.textContent = part.slice(1, -1); parent.append(c); }
    else if (part) parent.append(part);
  }
}

// options: echoes [{start, end, turn}] sorted, freshFrom (first character of the newest tokens), live, figure,
// source (a line under a figure), onEcho(turn).
export function renderReply(body, text, { echoes = [], freshFrom = Infinity, live = false, figure = false, source = '', onEcho } = {}) {
  const span = (parent, start, end) => {
    if (end <= start) return;
    if (start < freshFrom && end > freshFrom) { span(parent, start, freshFrom); span(parent, freshFrom, end); return; }
    if (start >= freshFrom) { const m = document.createElement('span'); m.className = 'fresh'; m.textContent = text.slice(start, end); parent.append(m); }
    else plain(parent, text.slice(start, end), !live);
  };
  const inline = (parent, start, end) => {
    let at = start;
    for (const echo of echoes) {
      if (echo.end <= at || echo.start >= end || echo.start < at) continue;
      span(parent, at, echo.start);
      const b = document.createElement('button'), stop = Math.min(echo.end, end);
      b.type = 'button'; b.className = 'echo-pointer' + (echo.start >= freshFrom ? ' fresh' : '');
      b.textContent = text.slice(echo.start, stop);
      b.title = 'Recalled from turn ' + (echo.turn + 1);
      b.setAttribute('aria-label', b.textContent + ', recalled from turn ' + (echo.turn + 1));
      b.onclick = () => onEcho?.(echo.turn);
      parent.append(b); at = stop;
    }
    span(parent, at, end);
  };
  const parts = blocks(text);
  body.replaceChildren();
  body.classList.toggle('live', live);
  if (figure && parts.length === 1 && parts[0].type === 'p' && text.length <= 48) {
    const p = document.createElement('p'); p.className = 'figure'; inline(p, parts[0].items[0].start, parts[0].items[0].end); body.append(p);
    if (source) { const s = document.createElement('p'); s.className = 'figure-source'; s.textContent = source; body.append(s); }
    return;
  }
  for (const part of parts) {
    if (part.type === 'pre') {
      const pre = document.createElement('pre'), code = document.createElement('code');
      code.textContent = text.slice(part.items[0].start, part.items[0].end); pre.append(code); body.append(pre);
    } else if (part.type === 'p') {
      const p = document.createElement('p'); inline(p, part.items[0].start, part.items[0].end); body.append(p);
    } else {
      const list = document.createElement(part.type);
      for (const item of part.items) { const li = document.createElement('li'), d = document.createElement('div'); inline(d, item.start, item.end); li.append(d); list.append(li); }
      body.append(list);
    }
  }
  if (!parts.length && live) body.append(document.createElement('p'));
}
