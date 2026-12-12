// Transfer the local passage ranker to dictionary glosses. A clue produces
// a suggestion with an attributed gloss, never a generated definition.
import {fold} from './mind/text.mjs';
import {alignment, passageTokens} from './passage-features.mjs';
import {weights} from './passage-weights.mjs';

const ascii={ş:'s',ğ:'g',ç:'c',ö:'o',ü:'u'};
const generic=new Set(('term word call called known thing someone somebody person part device used using use '+
  'name people give something kind type come get action usually '+
  'denir denilen adi isim verilen ad nasil sozcuk kelime terim yarayan kullanilan kullanan arac alet kisi kisilere kimse').split(' '));
const forbidden=/\b(?:i|we (?:bought|chose|saw|knew)|my|our|your|mine|yours|his|her|their|tomorrow|yesterday|future|next|except|without|instead|cannot|not|never|no|neither|secret|hidden|only|fictional|imaginary|benim|bizim|senin|yarin|dun|gizli|degil|haric|olmayan|disinda)\b/;

export function clueQuery(text) {
  if(typeof text!=='string'||text.length>180||/[\n<>:;\d]/.test(text)) return null;
  const q=fold(text.trim()).replace(/[?.!]$/,'').trim();
  if(forbidden.test(q)||/n['’]t\b|[?!.]/.test(q)) return null;
  const en=q.match(/^(?:what (?:do (?:you|we|people) call|is (?:the |a |another )?(?:(?:word|term|name) for|name of)) |(?:find|give me) (?:the |a )?(?:word|term) for |what(?:'s| is) (?:the |a )?(?:word|term) (?:that means|meaning) )(.+)$/)
    || q.match(/^(.{5,120}) is (?:known as|called) what$/)
    || q.match(/^what (?:is|are) (.+) called$/)
    || q.match(/^(?:which|what) ((?:instrument|device|tool|animal|bird|mammal|plant|tree|fruit|gas|metal|mineral|organ|profession|scientist|inventor|composer|painter|author|artist|astronomer|physicist|river|mountain|lake|ocean|island|planet) (?:is|was|has|can|does|helps|measures|detects|records|studies|flows|uses|wrote|painted|discovered|invented|composed|developed|produces|connects|separates) .+)$/);
  const tr=q.match(/^(.+?) (?:ne (?:ad verilir|denir|deniyor)|hangi (?:kelime|sozcuk) kullanilir|adi nedir|ne olarak adlandirilir)$/);
  if(!en&&!tr) return null;
  const lang=tr?'tr':'en', content=(tr||en)[1];
  const human=/\b(?:someone|somebody|person|people|one who|scientist|writer|author)\b/.test(content);
  const proper=/^(?:which|what) (?:inventor|composer|painter|author|artist|astronomer|physicist|river|mountain|lake|ocean|island|planet) /.test(q);
  const terms=clueTerms(content,lang).filter(t=>!generic.has(t)
    && !(t==='scientist'&&human&&content.includes(' who '))
    && !(t==='dali'&&content.includes('bilim dali')));
  if(terms.length<2||terms.length>9||!terms.some(t=>t.length>=4)) return null;
  return {lang,clue:{terms,type:'',human,proper}};
}

function stem(w,lang) {
  if(lang==='tr') {
    const root=w.replace(/(?:lari|leri|larin|lerin|larini|lerini|lar|ler|nin|nun|nda|nde|dan|den|yi|yu|ya|ye|ni|nu|na|ne|dir|dur|tir|tur|in|un|si|su|i|u|a|e)$/,'');
    if(root.length<3) return w;
    return root.length>5 ? root.replace(/[iu]$/,'') : root;
  }
  if(w==='electrical') return 'electric';
  if(w.length>5&&w.endsWith('ing')) return w.slice(0,-3).replace(/(.)\1$/,'$1');
  if(w.length>5&&w.endsWith('ed')) return w.slice(0,-2);
  return w;
}
function clueTerms(s,lang) {
  return [...new Set(passageTokens(s).map(t=>stem(t,lang)))];
}

// Keep only a small working set on the phone. Scan whole records in blocks,
// using literal anchors before parsing JSON. Yield for stop and model switches.
export async function searchClue(data, {clue,lang}, signal) {
  const anchors=clue.terms.filter(t=>t.length>=4).sort((a,b)=>b.length-a.length)
    .slice(0,2).map(t=>t.length>5?t.slice(0,-1):t);
  const decoder=new TextDecoder(), matches=new Map();
  let tick=performance.now(), scanned=0;
  for(let start=0;start<data.length;) {
    signal?.throwIfAborted();
    const end=data.indexOf(10,Math.min(data.length-1,start+192*1024));
    if(end<0) throw Error('Incomplete dictionary record');
    const block=decoder.decode(data.subarray(start,end+1));
    // Replacing a character with a single code unit preserves record offsets.
    const folded=block.replace(/[İı]/g,'i').toLowerCase().replace(/[şğçöü]/g,c=>ascii[c]);
    const visited=new Set();
    for(const key of anchors) {
      for(let at=folded.indexOf(key);at!==-1;at=folded.indexOf(key,at)) {
        const first=folded.lastIndexOf('\n',at)+1;
        at=folded.indexOf('\n',at)+1;
        if(visited.has(first)) continue;
        visited.add(first);
        if(++scanned>6500) return null;
        const row=block.slice(first,at);
        for(const entry of JSON.parse(row.slice(row.indexOf('\t')+1))) {
          const [name,pos,id,gloss]=entry;
          if(pos!=='n'||matches.has(id)||clue.proper!==/^\p{Lu}/u.test(name)||gloss.length>440||/[<>]/.test(gloss)) continue;
          if(clue.human&&!/^(?:(?:a|an|the) )?(?:person|someone|somebody|one who|man|woman|people|\w+ist|\w+er|\w+or)\b/i.test(gloss)) continue;
          const terms=clueTerms(gloss,lang);
          const a=alignment(clue,gloss,terms);
          if(a.n<2||a.coverage<0.66||a.missing.length>1||new Set(a.indices.filter(k=>k>=0)).size!==a.n) continue;
          if(a.missing.length && !/^(?:instrument|tool|device|machine|produce|create|form|provide|cause|show|cast|alet|cihaz)$/.test(a.missing[0])) continue;
          const score=a.features.reduce((s,v,j)=>s+v*weights[j],0);
          if(score>0) matches.set(id,{entry,score});
        }
      }
    }
    start=end+1;
    if(performance.now()-tick>16) {
      await new Promise(resolve=>setTimeout(resolve,0));
      tick=performance.now();
    }
  }
  signal?.throwIfAborted();
  const [best,second]=[...matches.values()].sort((a,b)=>b.score-a.score);
  if(!best) return null;
  if(second&&best.score-second.score<0.8) {
    // Two senses may give the same name. Keep the one that fits best.
    if(![...matches.values()].every(x=>best.score-x.score>=0.8||x.entry[0]===best.entry[0])) return null;
  }
  return best.entry;
}
