export const languageNotice = {
  en: 'Franok supports English and Turkish. Choose either language beside the message box.',
  tr: 'Franok Türkçe ve İngilizceyi destekler. Mesaj kutusunun yanından bu iki dilden birini seçebilirsin.',
};

// Plan's `language` decision is honoured only when the message itself points at a language Franok does
// not write: it names one, or it is mostly written in another script. A question that merely mentions
// languages ("Which language is spoken in Ankara?") is answered.
const others = [
  'german', 'deutsch', 'almanca', 'french', 'français', 'francais', 'fransızca', 'spanish', 'español', 'espanol', 'ispanyolca',
  'italian', 'italiano', 'italyanca', 'portuguese', 'português', 'portekizce', 'dutch', 'nederlands', 'felemenkçe', 'hollandaca',
  'russian', 'rusça', 'arabic', 'arapça', 'persian', 'farsi', 'farsça', 'greek', 'yunanca', 'chinese', 'mandarin', 'çince',
  'japanese', 'japonca', 'korean', 'korece', 'hindi', 'hintçe', 'polish', 'lehçe', 'swedish', 'isveççe', 'ukrainian', 'ukraynaca',
  'kurdish', 'kürtçe', 'azerbaijani', 'azerice', 'latin', 'latince', 'danish', 'dansk', 'danca', 'norwegian', 'norsk', 'norveççe',
  'finnish', 'suomi', 'fince', 'czech', 'çekçe', 'hungarian', 'macarca', 'romanian', 'rumence', 'bulgarian', 'bulgarca',
  'serbian', 'sırpça', 'croatian', 'hırvatça', 'hebrew', 'ibranice', 'urdu', 'urduca', 'bengali', 'bengalce', 'thai', 'tayca',
  'vietnamese', 'vietnamca', 'indonesian', 'endonezce', 'malay', 'malayca', 'swahili', 'catalan', 'katalanca', 'armenian', 'ermenice',
  'georgian', 'gürcüce', 'albanian', 'arnavutça',
];
const named = new RegExp(`(?:^|[^\\p{L}])(?:${others.join('|')})(?![\\p{L}])`, 'iu');

export function pointsAtOtherLanguage(text) {
  const value = String(text ?? '');
  if (named.test(value.toLocaleLowerCase('tr')) || named.test(value.toLowerCase())) return true;
  const letters = value.match(/\p{L}/gu) || [];
  const foreign = letters.filter((c) => !/\p{Script=Latin}/u.test(c)).length;
  return letters.length > 0 && foreign / letters.length > 0.5;
}
