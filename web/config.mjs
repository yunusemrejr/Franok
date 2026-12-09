export const defaults = {
  en: 'You are Franok. Reply in English. Answer the latest message directly and use earlier turns when relevant.',
  tr: "Sen Franok'sun. Türkçe yanıt ver. Son mesaja doğrudan cevap ver ve gerektiğinde önceki konuşmayı kullan.",
};
const WEB_FORMATS = ['q4', 'q8'];
const DESKTOP_FORMATS = ['q4', 'q8', 'f16'];
const FORMAT_RE = /^(q4|q8|f16)$/;
const MODEL_RE = /^[a-z0-9][a-z0-9-]{0,63}$/;
const clamp = (value, lo, hi, otherwise) =>
  Number.isFinite(+value) ? Math.max(lo, Math.min(hi, +value)) : otherwise;

export function settings(raw = {}) {
  return {
    system: typeof raw.system === 'string' ? raw.system.slice(0, 1800) : '',
    temperature: clamp(raw.temperature, 0, 1.5, 0),
    topP: clamp(raw.topP, 0.15, 1, 0.89),
    maxNew: Math.round(clamp(raw.maxNew, 8, 256, 80)),
    calculator: raw.calculator !== false,
    enterSends: raw.enterSends !== false,
    model: typeof raw.model === 'string' && MODEL_RE.test(raw.model) ? raw.model : '',
    format: typeof raw.format === 'string' && FORMAT_RE.test(raw.format) ? raw.format : '',
  };
}

// Normalizes both V2 multi-model release.json (`models`) and legacy flat `formats`.
export function releaseModels(release = {}) {
  const models = release?.models;
  if (models && typeof models === 'object' && !Array.isArray(models)) {
    const entries = Object.entries(models).filter(([id, spec]) => MODEL_RE.test(id) && spec && typeof spec === 'object');
    if (entries.length) {
      return entries.map(([id, spec]) => ({
        id,
        name: typeof spec.name === 'string' && spec.name ? spec.name : id,
        role: typeof spec.role === 'string' ? spec.role : '',
        defaultFormat: typeof spec.default === 'string' && spec.default ? spec.default : release.default || 'q4',
        parameters: Number.isFinite(spec.parameters) ? spec.parameters : (Number.isFinite(release.parameters) ? release.parameters : undefined),
        formats: spec.formats && typeof spec.formats === 'object' ? spec.formats : {},
        ...(typeof spec.tokenizer === 'string' && spec.tokenizer ? { tokenizer: spec.tokenizer } : {}),
      }));
    }
  }
  return [{
    id: typeof release?.defaultModel === 'string' && MODEL_RE.test(release.defaultModel) ? release.defaultModel : 'default',
    name: typeof release?.name === 'string' && release.name ? release.name : 'Franok',
    role: typeof release?.role === 'string' ? release.role : '',
    defaultFormat: typeof release?.default === 'string' && release.default ? release.default : 'q4',
    parameters: Number.isFinite(release?.parameters) ? release.parameters : undefined,
    formats: release?.formats && typeof release.formats === 'object' ? release.formats : {},
    ...(typeof release?.tokenizer === 'string' && release.tokenizer ? { tokenizer: release.tokenizer } : {}),
  }];
}

export function resolveModel(release = {}, modelId) {
  const list = releaseModels(release);
  if (typeof modelId === 'string' && modelId) {
    const hit = list.find((m) => m.id === modelId);
    if (hit) return hit;
  }
  if (typeof release?.defaultModel === 'string' && release.defaultModel) {
    const def = list.find((m) => m.id === release.defaultModel);
    if (def) return def;
  }
  return list[0];
}

// Formats exposed in the picker: web keeps Q4 first and optional Q8 (never F16); desktop adds F16.
export function availableFormats(release = {}, modelId) {
  const model = resolveModel(release, modelId);
  const allowed = release?.native === true ? DESKTOP_FORMATS : WEB_FORMATS;
  return allowed.filter((fmt) => Boolean(model.formats?.[fmt]));
}

// On web, Q4 is always the default first choice (Q8 optional when requested; never F16).
// On desktop (release.native === true), supports Q4, Q8 and F16 per user choice or model default.
export function weightFormat(release = {}, modelId, requestedFormat, legacyRequestedFormat) {
  // The worker still uses the legacy (release, navigator, modelId, format) call.
  if (arguments.length >= 4) { modelId = requestedFormat; requestedFormat = legacyRequestedFormat; }
  const model = resolveModel(release, modelId);
  const formats = model.formats || {};
  const native = release?.native === true;
  const allowed = native ? DESKTOP_FORMATS : WEB_FORMATS;
  const hasAny = Object.keys(formats).length > 0;
  if (typeof requestedFormat === 'string' && allowed.includes(requestedFormat)) {
    if (formats[requestedFormat] || !hasAny) return requestedFormat;
  }
  if (!native) {
    if (formats.q4 || !hasAny) return 'q4';
    if (formats.q8) return 'q8';
    return 'q4';
  }
  const preferred = allowed.includes(model.defaultFormat) ? model.defaultFormat : 'q4';
  if (formats[preferred] || !hasAny) return preferred;
  return allowed.find((fmt) => formats[fmt]) || 'q4';
}
