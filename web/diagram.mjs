const $ = (id) => document.getElementById(id);
const ns = 'http://www.w3.org/2000/svg';
const svg = (name, attrs) => {
  const node = document.createElementNS(ns, name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
};
const piece = (tok, id) => ({ 1: 'Start', 2: 'End', 5: 'EN', 6: 'TR' })[id] || tok.decode([id]).trim() || 'Space';
const percent = new Intl.NumberFormat('en', { style: 'percent', maximumFractionDigits: 2 }).format;
const probability = (v) => Number.isFinite(v) && v >= 0 && v <= 1;
const grid = 8, pitch = 48;
const preview = ['4', '2', '.', '…', '4', '2', '.'];
const previewNote = 'Illustration. Run trace to see model values.';

function readStep(step, index) {
  const delta = Array.isArray(step?.delta) && step.delta.length === grid * grid &&
    step.delta.every((v) => Number.isFinite(v) && v >= 0) ? step.delta : null;
  const hits = Array.isArray(step?.echo) ? step.echo.filter((h) => h && Number.isInteger(h.slot) &&
    h.slot >= 0 && h.slot < 8 && Number.isInteger(h.position) && h.position > 0 &&
    h.position <= index && probability(h.weight)) : [];
  const weights = new Map();
  for (const { position, weight } of hits) weights.set(position, (weights.get(position) || 0) + weight);
  return { delta, hits: Array.from(weights).sort((a, b) => b[1] - a[1]), null: step?.null };
}

export function bindDiagram({ tokenizer, run, windowSize }) {
  let ids = [], steps = [], labels = preview, tok, selected = 0, running = false, epoch = 0, peak = 0;
  const input = $('traceText'), language = $('traceLanguage'), slider = $('trace-position');
  const submit = $('run-trace'), predict = $('predictPiece'), prediction = $('predictionNote'), info = $('traceInfo');
  const chart = $('echo-arcs'), band = $('window-band'), pieces = $('tracePieces'), odds = $('pieceOdds');
  const rail = $('trace-rail'), matrix = $('delta-matrix'), scrubber = $('trace-scrubber'), resultBox = $('trace-result');
  const cells = Array.from({ length: grid * grid }, (_, i) => svg('rect', {
    x: 5 + i % grid * 12, y: 5 + Math.floor(i / grid) * 12, width: 10, height: 10, class: 'delta-cell',
  }));
  matrix.append(...cells, svg('path', { d: 'M2 9V2H9M95 2H102V9M102 95V102H95M9 102H2V95', class: 'delta-frame' }));

  function setTape(text, live) {
    labels = text;
    $('trace-tape').style.setProperty('--pieces', labels.length);
    chart.setAttribute('viewBox', `0 0 ${labels.length * pitch} 110`);
    band.setAttribute('viewBox', `0 0 ${labels.length * pitch} 23`);
    pieces.replaceChildren(...labels.map((label, i) => {
      const node = document.createElement(live ? 'button' : 'span');
      node.textContent = label;
      if (live) {
        node.type = 'button';
        node.title = `Token ${i + 1}: ${label}`;
        node.onclick = () => select(i);
      }
      return node;
    }));
  }

  function draw(index, start, hits, delta, live) {
    const x = (p) => (p + .5) * pitch, width = labels.length * pitch;
    const at = x(index);
    const marks = [svg('path', { d: `M0 106H${width}`, class: 'trace-baseline' })];
    const matches = new Set(), values = new Set();
    for (const [value, weight] of hits) {
      const match = value - 1, from = x(match), to = x(value);
      const lift = Math.min(100, 32 + Math.sqrt(index - match) * 24);
      matches.add(match); values.add(value);
      marks.push(svg('path', { d: `M${at} 105C${at} ${105 - lift} ${from} ${105 - lift} ${from} 105`,
        class: 'trace-arc', 'stroke-width': 1 + Math.min(1, weight) * 2.5 }),
      svg('path', { d: `M${from} 98v7h${to - from}m-5 -4l5 4l-5 4`, class: 'trace-value-link' }),
      svg('circle', { cx: from, cy: 105, r: 3, class: 'trace-match-dot' }));
    }
    marks.push(svg('path', { d: `M${at} 96v10`, class: 'trace-head' }));
    chart.replaceChildren(...marks);
    const left = start * pitch + 3, right = (index + 1) * pitch - 3;
    band.replaceChildren(svg('path', { d: `M${left} 4v8H${right}V4M${at} 12v8`, class: 'trace-window-line' }));
    for (const [pos, node] of Array.from(pieces.children).entries()) {
      node.dataset.state = pos === index ? 'current' : pos >= start && pos < index ? 'window' : 'other';
      node.toggleAttribute('data-match', matches.has(pos));
      node.toggleAttribute('data-value', values.has(pos));
      if (live) {
        node.setAttribute('aria-pressed', String(pos === index));
        const note = [pos >= start && pos <= index && 'in window', matches.has(pos) && 'Echo match', values.has(pos) && 'Echo value'].filter(Boolean);
        node.setAttribute('aria-label', `Token ${pos + 1}: ${labels[pos]}${note.length ? `, ${note.join(', ')}` : ''}`);
      }
    }
    matrix.toggleAttribute('data-measured', Boolean(delta));
    for (const [i, cell] of cells.entries()) {
      const col = i % grid, row = Math.floor(i / grid);
      const opacity = delta ? .12 + .88 * Math.sqrt(delta[i] / (peak || 1)) :
        (col === 3 && row === 4) ? 1 : (col === 3 || row === 4) ? .48 : .15;
      cell.setAttribute('opacity', opacity);
    }
  }

  function show(index) {
    selected = index; slider.value = index;
    const start = Math.max(0, index - windowSize + 1);
    const { hits, delta, null: noMatch } = steps[index];
    $('trace-output').textContent = `${index + 1} / ${ids.length}`;
    slider.setAttribute('aria-valuetext', `Token ${index + 1} of ${ids.length}: ${labels[index]}`);
    $('trace-window').textContent = `${index - start + 1} of ${windowSize} tokens in view${start ? ` · ${start} outside` : ''}`;
    $('trace-delta').textContent = `${index + 1} ${index ? 'updates' : 'update'} · 128 × 128 per head`;
    $('delta-source').textContent = delta ? 'Layer 1, head 1 · Mean magnitude in 16 × 16 tiles' : 'Schematic · State values unavailable';
    const reads = hits.slice(0, 3).map(([pos, w]) => `“${labels[pos - 1]}” → “${labels[pos]}” (${percent(Math.min(1, w))})`);
    if (hits.length > 3) reads.push(`+${hits.length - 3} more`);
    if (probability(noMatch) && hits.length) reads.push(`No match ${percent(noMatch)}`);
    $('trace-echo').textContent = reads.length ? reads.join(' · ') : 'No earlier match';
    draw(index, start, hits, delta, true);
    const current = pieces.children[index];
    const right = current.offsetLeft + current.offsetWidth;
    const match = hits.length && pieces.children[hits[0][0] - 1];
    const left = match && right - match.offsetLeft <= rail.clientWidth + 1 ? match.offsetLeft : current.offsetLeft;
    if (left < rail.scrollLeft) rail.scrollLeft = left;
    if (right > rail.scrollLeft + rail.clientWidth) rail.scrollLeft = right - rail.clientWidth;
    predict.disabled = running || !Number.isInteger(ids[index + 1]);
    prediction.textContent = index + 1 === ids.length ? 'Select an earlier token to compare the prediction with the next token.' : '';
    odds.replaceChildren();
  }

  function reset() {
    ++epoch;
    if (labels !== preview) setTape(preview, false);
    draw(5, 0, [[2, .7]], null, false);
    rail.scrollLeft = 0;
    resultBox.hidden = scrubber.hidden = true;
    info.textContent = previewNote;
    $('trace-window').textContent = `Direct access to the latest ${windowSize} tokens.`;
    $('trace-delta').textContent = 'One update per token · 128 × 128 per head';
    $('delta-source').textContent = 'Schematic';
    $('trace-echo').textContent = 'Find a repeat. Read what followed it.';
  }
  setTape(preview, false); reset();
  input.oninput = language.onchange = reset;
  $('trace-form').onsubmit = async (event) => {
    event.preventDefault();
    if (running || !input.value.trim()) return;
    reset(); running = true; submit.disabled = input.disabled = language.disabled = true;
    info.textContent = 'Preparing the trace…';
    try {
      tok = await tokenizer();
      ids = [1, language.value === 'tr' ? 6 : 5, ...tok.encode(input.value.trim())];
      if (ids.length < 3 || ids.some((id) => !Number.isInteger(id))) throw Error('The tokenizer could not read this sentence.');
      const result = await run({ type: 'trace', ids }, (text) => { info.textContent = text; });
      if (!Array.isArray(result.steps) || result.steps.length !== ids.length) throw Error('The model did not return a complete trace.');
      steps = result.steps.map(readStep);
      peak = steps.reduce((max, step) => step.delta ? Math.max(max, ...step.delta) : max, 0);
      setTape(ids.map((id) => piece(tok, id)), true);
      slider.max = ids.length - 1;
      resultBox.hidden = scrubber.hidden = false;
      info.textContent = 'Trace complete.';
      running = false;
      const first = steps.findLastIndex((step, index) => index + 1 < ids.length && step.hits.length);
      show(first < 0 ? Math.max(1, ids.length - 2) : first);
    } catch (error) { info.textContent = error.message || 'The trace could not run.'; }
    finally { running = false; submit.disabled = input.disabled = language.disabled = false; }
  };
  function select(index) { ++epoch; show(index); }
  slider.oninput = () => select(Number(slider.value));
  predict.onclick = async () => {
    if (running || !Number.isInteger(ids[selected + 1])) return;
    const index = selected, request = epoch;
    const stillHere = () => index === selected && request === epoch && !resultBox.hidden;
    running = true; submit.disabled = predict.disabled = true;
    prediction.textContent = 'Predicting on this device…';
    odds.replaceChildren();
    try {
      const result = await run({ type: 'predict', ids: ids.slice(0, index + 1), target: ids[index + 1] }, (text) => {
        if (stillHere()) prediction.textContent = text;
      });
      if (!stillHere()) return;
      if (!probability(result.target?.p) || !Array.isArray(result.top)) throw Error('The model did not return predictions.');
      prediction.textContent = 'Actual next token: ' + labels[index + 1] + ' · ' + percent(result.target.p);
      for (const row of result.top) {
        if (!row || !probability(row.p) || !Number.isInteger(row.id) || row.id < 0 || row.id >= tok.pieces.length) continue;
        const li = document.createElement('li'), label = document.createElement('span'), meter = document.createElement('meter'), value = document.createElement('span');
        label.className = 'piece-label'; label.textContent = piece(tok, row.id);
        meter.max = 1; meter.value = row.p; meter.setAttribute('aria-hidden', 'true');
        value.className = 'piece-percent'; value.textContent = percent(row.p);
        li.append(label, meter, value); odds.append(li);
      }
    } catch (error) { if (stillHere()) prediction.textContent = error.message || 'Prediction failed.'; }
    finally { running = false; submit.disabled = false; predict.disabled = !Number.isInteger(ids[selected + 1]); }
  };
}
