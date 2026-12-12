// Autoregressive specialist for short, single-question replies. The same
// projected Franok-1 embeddings feed the last-token layer and score each step.
import { Franok1Tokenizer } from './franok1-tokenizer.mjs';
import { supportsFact } from './mind/know.mjs';
import { fold } from './mind/text.mjs';

function normalize(vector) {
  let sum = 0;
  for (const v of vector) sum += v*v;
  if (sum) for (let i=0; i<vector.length; i++) vector[i] /= Math.sqrt(sum);
  return vector;
}

function product(rows, x) {
  const y = new Float32Array(rows.length);
  for (let i=0; i<rows.length; i++) {
    const row = rows[i];
    let total=0;
    for (let j=0; j<x.length; j++) total += row[j]*x[j];
    y[i] = total;
  }
  return y;
}

function parse(bytes) {
  const view = new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  const invalid = () => { throw Error('Invalid Franok-1 fact head'); };
  if (bytes.length<8 || view.getUint32(0)!==0x46525131) invalid();
  let offset=8+view.getUint32(4,true);
  if (offset > bytes.length || offset > 500000) invalid();
  const meta=JSON.parse(new TextDecoder().decode(bytes.subarray(8,offset)));
  const {features,idf,anchors,tokens,pieces}=meta;
  if (![features,idf,anchors,tokens,pieces].every(Array.isArray) ||
      features.length!==idf.length || !idf.every(Number.isFinite) ||
      pieces.length!==tokens.length || !tokens.every(i=>Number.isInteger(i) && i>=0 && i<16384) ||
      !tokens.includes(2) || !anchors.length || bytes.length>4_000_000) invalid();
  function read(n,width) {
    if (offset+n*(4+width)>bytes.length) invalid();
    const rows=[];
    let pos=offset+n*4;
    for(let i=0;i<n;i++) {
      const scale=view.getFloat32(offset+4*i,true);
      if (!(scale>0 && scale<1000)) invalid();
      const row=new Float32Array(width);
      for (let j=0;j<width;j++) row[j]=view.getInt8(pos++)*scale;
      rows.push(row);
    }
    offset=pos;
    return rows;
  }
  const lex=read(features.length,96), keys=read(anchors.length,96).map(normalize);
  const table=read(tokens.length+1,192).map(normalize);
  const prompt=read(192,96), last=read(192,192), step=read(40,192);
  const out=read(192,192), [bias]=read(1,192);
  if (offset!==bytes.length) invalid();
  return {meta, lex, keys, table, prompt, last, step, out, bias};
}

const terms = text => fold(text.normalize('NFKD')).match(/[\p{L}\p{N}]+/gu) || [];
export function loadFactHead(bytes) {
  const {meta,lex,keys,table,prompt,last,step,out,bias}=parse(bytes);
  const {tokens,pieces,features,idf,anchors}=meta;
  const vocabulary = new Map(features.map((k,i)=>[k,i]));
  const tokenizer = new Franok1Tokenizer({model:{vocab:Object.fromEntries(pieces.map((p,i)=>[p,tokens[i]]))}});
  const readout=table.slice(0,-1);
  function encode(text) {
    const words=terms(text), active=new Set(words);
    for (const word of words) {
      const chars=Array.from('^'+word+'$');
      for(let i=0; i+2<chars.length; i++) active.add('#'+chars.slice(i,i+3).join(''));
    }
    const q = new Float32Array(96);
    for (const feature of active) {
      const i=vocabulary.get(feature);
      if (i!==undefined) for (let j=0;j<96;j++) q[j]+=lex[i][j]*idf[i];
    }
    return normalize(q);
  }
  function predict(text, diagnostic=false) {
    if (!text || text.length>240 || text.includes('\n')) return null;
    const q=encode(text), scores=product(keys,q);
    let top=0, runner=-1;
    for (let i=1;i<scores.length;i++) if(scores[i]>scores[top]) top=i;
    const [topic,lang]=anchors[top];
    for (let i=0;i<scores.length;i++) if(anchors[i][0]!==topic) runner=Math.max(runner,scores[i]);
    const similarity=scores[top], gap=similarity-runner;
    if (!diagnostic && (similarity<0.86 || gap<0.08)) return null;
    const context=product(prompt,q), reply=[];
    let previous=tokens.length, minProb=1;
    for (const position of step) {
      const h=product(last,table[previous]);
      for(let i=0;i<h.length;i++) {
        const x=h[i]+position[i]+context[i];
        h[i]=x/(1+Math.exp(-x));
      }
      const z=product(out,h);
      for(let i=0;i<z.length;i++) z[i]+=bias[i];
      const logits=product(readout,normalize(z));
      let best=0;
      for(let i=1;i<logits.length;i++) if(logits[i]>logits[best]) best=i;
      let mass=0;
      for(const score of logits) mass+=Math.exp((score-logits[best])*36);
      minProb=Math.min(minProb,1/mass);
      if(tokens[best]===2) return {text:tokenizer.decode(reply),topic,lang,similarity,gap,minProb,ended:true};
      previous=best;
      reply.push(tokens[best]);
    }
    return diagnostic ? {text:tokenizer.decode(reply),topic,lang,similarity,gap,minProb,ended:false} : null;
  }
  return {predict};
}

// Generation alone cannot establish a fact. Check the complete generated
// text against the local record identified by an independent similarity score.
export function isFactPrompt(text) {
  if (!text || text.length>240 || /[\n<>]|\?.+\?/u.test(text)) return false;
  const q=fold(text.trim());
  if (!/\?$|^(?:what|who|where|when|which|why|how|give|name|state|tell me|explain)\b|\b(?:nedir|kimdir|kactir|nerededir|hangisidir|neden|nasil|nerede|ne zaman|hangi)\b/.test(q)) return false;
  return !/\b(?:write|poem|story|joke|translate|compare|versus|vs|code for|plot|imagine|pretend|saka|siir|cevir|karsilastir)\b/.test(q);
}

export function checkedFact(model, text, kb) {
  if (!model || !kb?.facts || !isFactPrompt(text)) return null;
  const words=terms(text);
  if (words.length<2 || words.length>28 ||
      words.some(w=>/^(my|our|i|me|your|we|you|mine|not|except|instead|next|today|current|latest|ben|benim|biz|bizim|sen|degil|haric|bugun|guncel)$/.test(w))) return null;
  const r=model.predict(text);
  if (!r?.ended || r.minProb<0.18) return null;
  const entry=kb.facts.find(f=>f.row.id===r.topic);
  if (!entry || entry.row.a[r.lang]!==r.text) return null;
  const {row}=entry;
  if (!supportsFact(entry,text)) return null;
  return {text:r.text,topic:r.topic,lang:r.lang,reference:row.q[r.lang][0], citation:row.say[r.lang]};
}
