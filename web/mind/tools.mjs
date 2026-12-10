// What the app does when Helm decides not to write: the exact calculator, the language notice, or a maker.
// `event` is the runtime's plan event (class indices); `names` the class names the runtime reported.
import { calculate } from '../calculator.mjs';
import { languageNotice } from '../language.mjs';
import { MAKERS, build, describe, wholeWords } from '../make.mjs';

export function act(event, text, lang, { tok, names }) {
  if (!event || event.lowConfidence || !names?.decision) return null;
  const decision = names.decision[event.forced?.decision ?? event.decision?.top];
  if (decision === 'compute') {
    const result = calculate(text, lang);
    return result && { text: result.text, source: result.expression, tool: 'calculator' };
  }
  if (decision === 'language') return { text: languageNotice[lang], tool: 'language' };
  if (!MAKERS.includes(decision)) return null;
  const decoder = new TextDecoder();
  const pieces = tok.encode(text).map((id) => decoder.decode(tok.pieces[id], { stream: true }));
  // Pick covers the message tokens and the END after them.
  const tags = (event.pick || []).map((c) => names.pick?.[c] || 'none');
  const pick = tags.length === pieces.length + 1 ? wholeWords(pieces, tags.slice(0, pieces.length)) : pieces.map(() => 'none');
  const made = build(decision, { text, lang, pieces, pick, tone: names.tone?.[event.tone?.top] });
  return made && { made, text: describe(made, lang), tool: decision };
}

// Decision classes the app may take over, as indices for the runtime's hold rule.
export function holdable(names, { language = false } = {}) {
  return ['compute', ...(language ? ['language'] : []), ...MAKERS]
    .map((name) => names?.decision?.indexOf(name) ?? -1)
    .filter((i) => i >= 0);
}
