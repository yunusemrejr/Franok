import assert from 'node:assert/strict';
import { languageNotice } from '../web/language.mjs';
assert.equal(typeof languageNotice, 'object');
assert.notEqual(languageNotice, null);
for (const language of ['en', 'tr']) {
  assert.equal(typeof languageNotice[language], 'string');
  assert.ok(languageNotice[language].trim().length > 0);
}
console.log('ok: language notice');

const { pointsAtOtherLanguage } = await import('../web/language.mjs');
for (const text of ['Which language is spoken in Ankara?', 'Translate hello to Turkish.', 'Ankara’da hangi dil konuşulur?', 'İngilizce yaz', 'What is 2+2?', 'I like Thailand and malaysia.', ''])
  assert.equal(pointsAtOtherLanguage(text), false, text);
for (const text of ['Antworte bitte auf Deutsch.', 'Answer in German please', 'Bunu Fransızca yaz', 'ISPANYOLCA cevap ver', 'Привет, как дела?', 'こんにちは', 'reply in español', 'Please reply in Danish', 'Macarca yaz'])
  assert.equal(pointsAtOtherLanguage(text), true, text);
console.log('ok: language decision guard');
