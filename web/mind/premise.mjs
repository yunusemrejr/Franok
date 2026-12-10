// Questions no model can answer from its weights: facts about the user that the conversation never gave,
// and outcomes that have not happened yet. Both get a plain "can't know" answer instead of an invented one.
import { fold } from './text.mjs';

const PERSONAL = [
  // [what the question asks, a pattern that would show the user already said it]
  [/\bwhat(?:'s| is| was)? my (?:name|age|job|address|password|phone number|birthday|favou?rite \w+)\b|\bhow old am i\b|\bwhere do i (?:live|work)\b|\bwhen (?:is|was) my birthday\b/,
    /\bmy (?:name|age|job|address|password|phone|birthday|favou?rite)\b|\bi am \d|\bi'?m \d|\bi (?:live|work)\b|\bcall me\b/],
  [/\bwhat did i (?:eat|have for|drink|cook|buy|watch)\b/, /\bi (?:ate|had|drank|cooked|bought|did|watched|said)\b/],
  [/\bwhat am i (?:thinking(?: of| about)?|holding|wearing)\s*(?:right now|now)?\s*\??$\b/, /\bi(?:'m| am) (?:thinking|doing|holding|wearing)\b/],
  [/\b(?:benim )?ad[iı]m ne\b|\bismim ne\b|\bkac yasindayim\b|\bnerede yasiyorum\b|\bdogum gunum ne\w*\b|\bne yedim\b|\bne icdim\b/,
    /\b(?:benim )?ad[iı]m \p{L}+|\bismim \p{L}+|\byasindayim\b|\b\d+ yasinda|\byasiyorum\b|\byedim\b|\bictim\b/u],
];
const FUTURE = /\b(?:tomorrow|next (?:week|month|year)|will (?:the |it )?(?:\w+ ){0,3}(?:be|win|cost|rise|fall|go up|go down)|in 20[3-9]\d|yarin|haftaya|gelecek (?:hafta|ay|yil)|olacak|kazanacak)\b/;
const MARKET = /\b(?:stock|share price|price of (?:bitcoin|gold|oil|\w+ shares?)|bitcoin|lottery|winning numbers|exchange rate|who will win|which team will win|borsa|hisse|fiyati?|loto|piyango|doviz|dolar kuru|kim kazanacak|hangi takim kazanacak)\b/;

const SAY = {
  en: { personal: "I can't know that: you haven't told me in this conversation. Tell me and I'll keep it in mind.",
    future: "I can't predict that. It hasn't happened yet, and I have no live data such as prices or results." },
  tr: { personal: 'Bunu bilemem: bu konuşmada bana söylemediniz. Söylerseniz aklımda tutarım.',
    future: 'Bunu tahmin edemem. Henüz olmadı ve fiyat ya da sonuç gibi canlı verilere erişimim yok.' },
};

/** @returns {{kind:'personal'|'future', text:string}|null} */
export function unknowable(text, lang = 'en', turns = []) {
  // Only a short, plain question qualifies: code, pasted text or a long message carries its own context.
  if (/```|\n/.test(text) || String(text).split(/\s+/).length > 14) return null;
  const ask = fold(text);
  const said = [ask, ...turns.filter((t) => t.role === 'user').map((t) => fold(t.text))];
  const say = SAY[lang] ?? SAY.en;
  for (const [question, statement] of PERSONAL) {
    if (!question.test(ask)) continue;
    // The question part removed, does any message state the fact?
    if (said.some((s) => statement.test(s.replace(question, ' ')))) return null;
    return { kind: 'personal', text: say.personal };
  }
  if (FUTURE.test(ask) && MARKET.test(ask)) return { kind: 'future', text: say.future };
  return null;
}
