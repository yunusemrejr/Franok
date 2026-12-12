// A headword checks a membership filter first. A clue searches the language
// archive directly. No query, term or hash is ever put in a request.
import { clueQuery, searchClue } from './clues.mjs';
import { lexicons } from './lexicon-data.mjs';

const encoder = new TextEncoder(), decoder = new TextDecoder('utf-8', {fatal:true});
const source = {en:'Open English Wordnet 2025+ · CC BY 4.0', tr:'Türkçe WordNet KeNet · CC BY-SA 4.0'};
const labels = {
  en:{n:'noun',v:'verb',a:'adjective',s:'adjective',r:'adverb'},
  tr:{n:'isim',v:'fiil',a:'sıfat',s:'sıfat',b:'zarf',r:'zamir',i:'ünlem',c:'bağlaç',p:'edat'},
};
const clean = s => s.normalize('NFC').trim().replace(/[’‘]/g,"'").replace(/\s+/g,' ');
function term(value,lang) {
  const bare=clean(value).replace(/^["“'](.+)["”']$/u,'$1');
  const key=(lang==='en' ? bare.replace(/^(?:a|an|the) +/i,'') : bare).toLocaleLowerCase(lang);
  if (!/^[\p{L}\p{N}][\p{L}\p{N} '\-]{1,71}$/u.test(key) || !/\p{L}/u.test(key) || key.split(' ').length>6) return null;
  if (/^(?:my|your|our|his|her|their|this|that|benim|bizim|senin|onun|bu|şu)\b/.test(key)) return null;
  return key;
}

// Match the whole question. Never drop an unmatched condition or substitute
// a nearby word for an unfamiliar one.
export function lexiconQuery(text, previous) {
  if (typeof text!=='string' || text.length>200 || /[\n<>]/.test(text)) return null;
  const q=clean(text).replace(/[?.!]$/,'').trim();
  let lang='en', names, synonyms=false;
  if (/^explain (?:how|why|where|when|what|the following|this|my|your)\b/i.test(q)) return null;
  const compare=q.match(/^(?:compare |(?:what is|what's) the difference between )(.+?) (?:and|with|vs\.?) (.+)$/iu);
  const contrast=q.match(/^(.+?) (?:ile|ve) (.+?) arasındaki fark (?:nedir|ne)$/iu);
  const same=q.match(/^(?:give me |what (?:is|are) )?(?:a |some )?synonyms? (?:for|of) (.+)$/iu);
  const idea=q.match(/^(?:(?:please )?define |(?:what is|what's) (?:the (?:definition|meaning) of )?|meaning of |explain )(.+)$/iu)
    || q.match(/^what does (.+) mean$/iu);
  const turkish=q.match(/^(.+?) (?:kelimesi |sözcüğü )?(?:nedir|ne demek|ne anlama gelir|ne demektir|anlamı nedir)$/iu);
  if (compare) names=compare.slice(1);
  else if(contrast) { lang='tr'; names=contrast.slice(1); }
  else if(same) { names=[same[1]]; synonyms=true; }
  else if(turkish) { lang='tr'; names=[turkish[1]]; }
  else if(idea) names=[idea[1]];
  else if(previous?.route==='dictionary' && /^(?:what about |how about |peki )/iu.test(q)) {
    lang=previous.lang==='tr'?'tr':'en';
    names=[q.replace(/^(?:what about |how about |peki )/iu,'')];
  } else return null;
  const terms=names.map(s=>term(s,lang));
  return terms.every(Boolean) && new Set(terms).size===terms.length
    ? {lang,terms,synonyms,spelling:names.map(clean)} : null;
}

// A proper name alone is not evidence of a person, date or place. Require
// a corresponding noun sense and a supporting pattern in the actual gloss.
function namedQuery(text) {
  if(typeof text!=='string'||text.length>110||/[\n<>]/.test(text)) return null;
  const q=clean(text).replace(/[?!.]$/,'').trim();
  const person=q.match(/^who (?:was|is) (.+)$/i);
  const place=q.match(/^where is (.+?)(?: located| situated)?$/i);
  const date=q.match(/^when (?:was (.+) born|did (.+) die)$/i);
  const name=person?.[1]||place?.[1]||date?.[1]||date?.[2];
  if(!name||!/^(?:the )?[\p{L}]+(?:[- '][\p{L}]+){0,5}$/iu.test(name)) return null;
  const key=term(name,'en');
  if(!key) return null;
  return {lang:'en',terms:[key],spelling:[name],named:place?'place':date?'dates':'person'};
}
function namedSense([word,pos,,definition],kind) {
  if(pos!=='n'||!/^\p{Lu}/u.test(word)) return false;
  if(kind==='place') return /\b(?:city|town|capital|mountain|peak|island|river|lake|forest|country|republic|region|village|sea|ocean|archipelago|reef|desert|waterfall|port|strait|peninsula|province|volcano|bay|canal|county|range|landmark|temple|palace|museum|cathedral|park|monument|castle|bridge|tower)\b/i.test(definition.slice(0,72))
    && /\b(?:in|on|near|between|from|off|of) (?:the )?(?:(?:north|south|east|west|central|coast|border|of)\w* ){0,4}\p{Lu}/u.test(definition);
  if(/\b(?:war|battle|revolution|dynasty|era|period|empire|revolt|conflict|siege)\b/i.test(definition.slice(0,30))) return false;
  return /\(\d{3,4}[-–]\d{3,4}\)[.]?$/u.test(definition);
}

// A short alias or a valid-looking suffix can point to a different topic.
// Keep full topic matches, but prefer an exact headword to a partial note.
export function dictionaryRequest(text, result, found, previous) {
  if (result && !['notes','missing'].includes(result.tool)) return null;
  if(result?.tool!=='notes') {
    const clue=clueQuery(text);
    if(clue) return clue;
    const named=namedQuery(text);
    if(named) return named;
  }
  const query=lexiconQuery(text,previous);
  if (!query || result?.tool!=='notes') return query;
  const topic=found.notes?.[0]?.note?.terms?.[query.lang]?.[0];
  if (query.synonyms) return query;
  if (query.terms.length>1 && found.notes?.[0]?.id.includes('-vs-')) return null;
  return topic && term(topic,query.lang)===query.terms[0] ? null : query;
}

export function possible(index, key) {
  let hash=2166136261;
  for(const b of encoder.encode(key)) hash=Math.imul(hash^b,16777619);
  const stride=(hash>>>16)|(hash<<16)|1;
  for(let i=0;i<6;i++) {
    const bit=(hash+i*stride)&(index.length*8-1);
    if(!(index[bit>>>3] & (1<<(bit&7)))) return false;
  }
  return true;
}

// Binary search UTF-8 records directly, without allocating an object graph
// for hundreds of thousands of definitions on mobile devices.
export function lookup(data, key) {
  const wanted=encoder.encode(key);
  let lo=0, hi=data.length;
  while(lo<hi) {
    let start=(lo+hi)>>>1;
    while(start>lo && data[start-1]!==10) start--;
    let i=0;
    while(i<wanted.length && data[start+i]===wanted[i]) i++;
    if(i===wanted.length && data[start+i]===9) {
      const end=data.indexOf(10,start+i);
      if(end<0) throw Error('Incomplete dictionary entry');
      return JSON.parse(decoder.decode(data.subarray(start+i+1,end)));
    }
    if(i<wanted.length && data[start+i]<wanted[i]) {
      const end=data.indexOf(10,start);
      if(end<0) break;
      lo=end+1;
    } else hi=start;
  }
  return null;
}

export function createLexicon(read) {
  const cache=new Map();
  async function load(spec,signal) {
    if(cache.has(spec.file)) return cache.get(spec.file);
    const bytes=await read(spec,signal);
    if(bytes.byteLength!==spec.bytes) throw Error('Incomplete dictionary file');
    const digest=await crypto.subtle.digest('SHA-256',bytes);
    const hex=Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,'0')).join('');
    if(hex!==spec.sha256) throw Error('Dictionary checksum failed');
    let result=bytes;
    if(spec.expanded) {
      const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
      result=new Uint8Array(await new Response(stream).arrayBuffer());
      if(result.length!==spec.expanded) throw Error('Incomplete dictionary data');
      for(const path of cache.keys()) if(!path.endsWith('-index.bin')) cache.delete(path);
    }
    signal?.throwIfAborted();
    cache.set(spec.file,result);
    return result;
  }
  return async (query,signal) => {
    if(!query) return null;
    const {lang,terms,synonyms}=query, spec=lexicons[lang];
    if(query.clue) {
      const hit=await searchClue(await load(spec,signal),query,signal);
      if(!hit) return null;
      const [word,,id,definition,aliases]=hit;
      const tr=lang==='tr';
      return {route:'dictionary',tool:'dictionary',lang,suggestion:true,
        text:(tr?'Olası eşleşme':'Possible match')+' · **'+[word,...aliases].join(', ')+'**\n'+definition,
        reference:source[lang],citation:(tr?'TUR10-':'oewn-')+id};
    }
    const filter=await load(spec.index,signal);
    if(!terms.every(t=>possible(filter,t))) return null;
    const data=await load(spec,signal);
    const paragraphs=[], ids=[];
    for(const [i,key] of terms.entries()) {
      const rows=lookup(data,key);
      if(!rows) return null;
      if(query.named) {
        const hits=rows.filter(row=>namedSense(row,query.named));
        if(hits.length!==1) return null;
        const [word,,id,definition]=hits[0];
        return {route:'dictionary',tool:'dictionary',lang,text:'**'+word+'**\n'+definition,
          reference:source[lang],citation:'oewn-'+id};
      }
      const eligible=rows.filter(([word,,,,related])=>
        (!synonyms || related.length) && (!/^[A-Z]{2,}$/.test(word) || query.spelling[i].endsWith(word)));
      const selected=eligible.sort((a,b)=>Number(b[0]===query.spelling[i])-Number(a[0]===query.spelling[i])).slice(0,terms.length>1?1:3);
      if(!selected.length) return null;
      const senses=selected.map(([word,pos,id,definition,related])=>{
        ids.push((lang==='tr'?'TUR10-':'oewn-')+id);
        const kind=labels[lang][pos];
        const title=synonyms?related.join(', '):word;
        return '**'+title+'**'+(kind?' · '+kind:'')+'\n'+definition;
      });
      paragraphs.push(senses.join('\n\n'));
    }
    return {route:'dictionary',tool:'dictionary',lang,text:paragraphs.join('\n\n'),
      reference:source[lang],citation:ids.join(' · ')};
  };
}
