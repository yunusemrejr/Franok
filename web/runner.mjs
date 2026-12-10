// The generation core shared by the browser worker and the Node evaluation: session states, prefill, the plan,
// decoding with the app's controls, and snapshots. The caller supplies the engine, the tokenizer and an emit
// function that receives the same events the worker posts to the page.
import { checkPlanForce, PLAN_CLASSES } from './engine.mjs';
import { sampleToken } from './sampling.mjs';
import { createGuide, logProb, loopAt } from './mind/decode.mjs';

const END = 2, USER = 3, ASSISTANT = 4;
const ECHO_THRESHOLD = 0.3;
const KEPT_SESSIONS = 3;
const PREFILL_CHUNK = 16;
const MAX_PREFIX = 64, MAX_BIAS = 256, MAX_COPY = 2048;

const startsWith = (ids, prefix) => prefix.length <= ids.length && prefix.every((id, i) => id === ids[i]);

function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function planClasses(engine) {
  if (engine?.hasHelm && engine.c?.helm) return { ...engine.c.helm.turn_heads, mode: engine.c.helm.mode, pick: PLAN_CLASSES.pick };
  return PLAN_CLASSES;
}

// Sentence ends seen so far in a reply, outside code; decimals and list numbers do not count.
const sentenceEnds = (text) => (text.replace(/```[\s\S]*?(```|$)/g, '').match(/(?<!(?:^|\n)\s*\d{1,2})[.!?](?=\s)/g) || []).length;

export class Runner {
  // ctrl: the weights were trained for the runtime's controller (franok-echo-v3 and later) and the runtime has it.
  constructor(engine, tok, emit, { ctrl = false, yieldTurn = async () => {} } = {}) {
    this.engine = engine;
    this.tok = tok;
    this.emit = emit;
    this.breathe = yieldTurn;
    this.hasCtrl = Boolean(ctrl && engine.w?.ctrl_sample);
    this.live = null; // { session, tokens, held } describes the state inside the engine
    this.stored = new Map(); // session -> up to two { tokens, snap, held }, the newest last; sessions in order of use
    this.stopped = false;
  }

  remember(session, tokens, snap, held) {
    const older = (this.stored.get(session) ?? []).filter((e) => e.tokens.length < tokens.length && startsWith(tokens, e.tokens)).slice(-1);
    this.stored.delete(session);
    this.stored.set(session, [...older, { tokens, snap, held }]);
    while (this.stored.size > KEPT_SESSIONS) this.stored.delete(this.stored.keys().next().value);
  }

  // Keeps whatever the engine holds for its session before the engine is reused.
  park() {
    const { live, engine } = this;
    if (live?.tokens && engine.position) this.remember(live.session, live.tokens.slice(), engine.snapshot(), live.held);
    this.live = null;
  }

  checkIds(ids) {
    if (!Array.isArray(ids) || !ids.length || ids.some((id) => !Number.isInteger(id) || id < 0 || id >= this.engine.vocab))
      throw Error('The prompt contains an invalid token.');
  }

  checkHold(hold) {
    if (hold === undefined) return;
    const { engine } = this;
    const count = engine.hasPlan ? (engine.planSizes.get('decision') ?? 0) : PLAN_CLASSES.decision.length;
    if (!hold || !Array.isArray(hold.decision) || !Number.isFinite(hold.min) || hold.min < 0 || hold.min > 1 ||
        [...hold.decision].some((i) => !Number.isInteger(i) || i < 0 || i >= count))
      throw Error('Invalid Plan hold condition.');
  }

  // Validates the app's decoding controls; anything malformed is rejected rather than ignored.
  controls({ prefix, bias, copy, stop }) {
    const vocab = this.engine.vocab;
    const tokenList = (list, max, label) => {
      if (list === undefined) return [];
      if (!Array.isArray(list) || list.length > max || list.some((id) => !Number.isInteger(id) || id < 16 || id >= vocab))
        throw Error('Invalid ' + label + '.');
      return list;
    };
    const pre = tokenList(prefix, MAX_PREFIX, 'reply prefix');
    let pairs = [];
    if (bias !== undefined) {
      if (!Array.isArray(bias) || bias.length > MAX_BIAS || bias.some((p) => !Array.isArray(p) || !Number.isInteger(p[0]) ||
          p[0] < 0 || p[0] >= vocab || !Number.isFinite(p[1]) || Math.abs(p[1]) > 100)) throw Error('Invalid logit bias.');
      pairs = bias;
    }
    let guide = null;
    if (copy !== undefined) {
      if (!copy || !Array.isArray(copy.seqs) || !(copy.strength >= 0 && copy.strength <= 10) || !(copy.open >= 0 && copy.open <= 5))
        throw Error('Invalid copy guidance.');
      let total = 0;
      for (const seq of copy.seqs) total += tokenList(seq, MAX_COPY, 'copy sequence').length;
      if (total > MAX_COPY) throw Error('Copy guidance is too long.');
      guide = copy;
    }
    if (stop !== undefined && (!stop || typeof stop !== 'object' || (stop.sentences !== undefined && !(Number.isInteger(stop.sentences) && stop.sentences >= 1)) ||
        (stop.newline !== undefined && typeof stop.newline !== 'boolean')))
      throw Error('Invalid stop rule.');
    const steer = createGuide({ bias: pairs, copy: guide?.seqs ?? [], strength: guide?.strength ?? 0, open: guide?.open ?? 0, pieces: this.tok.pieces });
    return { prefix: pre, steer, stop: stop ?? {} };
  }

  // A held prompt owns the logits for its final ASSISTANT, even when its session is parked.
  resume(session, ids, force) {
    const { live, engine } = this;
    const current = live?.session === session ? live : null;
    const entries = this.stored.get(session) ?? [];
    const exactHeld = (e) => e?.held && e.tokens?.length === ids.length && startsWith(ids, e.tokens);
    const held = exactHeld(current) ? current : entries.findLast(exactHeld);
    const sameForce = held && [...engine.planSizes.keys()].every((head) => held.held.plan.forced[head] === force[head]);
    if (sameForce && held === current) return ids.length;
    if (!held && current?.tokens && current.tokens.length < ids.length && startsWith(ids, current.tokens)) return current.tokens.length;
    // When an override changes, replay the prompt exactly as a fresh run, without inheriting earlier overrides.
    const entry = sameForce ? held : held ? null : entries.findLast((e) => e.tokens.length < ids.length && startsWith(ids, e.tokens));
    if (!current) this.park();
    this.live = null;
    if (entry) {
      engine.restore(entry.snap);
      this.live = { session, tokens: entry.tokens.slice(), held: sameForce ? entry.held : undefined };
      return entry.tokens.length;
    }
    engine.reset();
    this.live = { session, tokens: [] };
    return 0;
  }

  async generate({ session, ids, maxTokens, temperature, topP, seed, force, hold, prefix, bias, copy, stop, minTokens }) {
    const { engine, tok } = this;
    const tell = this.emit;
    this.checkIds(ids);
    const overrides = checkPlanForce(force, engine.hasPlan ? engine.planSizes : undefined);
    this.checkHold(hold);
    if (Object.keys(overrides).length && (!engine.hasPlan || ids.at(-1) !== ASSISTANT))
      throw Error('Plan overrides require a Plan model and a prompt ending in ASSISTANT.');
    const rules = this.controls({ prefix, bias, copy, stop });
    const options = { temperature: Math.min(1.5, Math.max(0, +temperature || 0)), topP: Math.min(1, Math.max(0.15, +topP || 0.89)) };
    const controller = this.hasCtrl ? { ...options, targetTau: 2.5, minP: 0.05, dryMult: 0.8, dryBase: 1.75, seed: Number.isFinite(seed) ? seed : Math.floor(Math.random() * 4294967296) } : null;
    const limit = Math.max(1, Math.min(4096, Math.floor(+maxTokens) || 80));
    // A reply may not end before this many tokens (Thread asks for it when a short answer would not do).
    const floor = Math.max(0, Math.min(limit - 1, Math.floor(+minTokens) || 0));
    const random = Number.isFinite(seed) ? seeded(seed) : Math.random;
    const reused = this.resume(session, ids, overrides);
    const live = this.live;
    const total = ids.length - reused;
    const tail = ids.length - 1;
    // Only an exact continuation may use retained logits; a longer prompt gets a new final ASSISTANT.
    const retained = total === 0 ? live.held : null;
    live.held = undefined;
    let logits = retained?.logits;
    for (let at = reused; at < tail && !this.stopped; ) {
      const to = Math.min(at + PREFILL_CHUNK, tail);
      engine.feed(ids.slice(at, to));
      live.tokens.push(...ids.slice(at, to));
      at = to;
      tell('prefill', { done: at - reused, total });
      await this.breathe();
    }
    if (total && !this.stopped) {
      // Kept without the final token, so a regenerated or extended prompt resumes from it.
      if (tail > reused) this.remember(session, live.tokens.slice(), engine.snapshot());
      engine.setPlanForce(overrides);
      logits = engine.feed([ids[tail]], true);
      live.tokens.push(ids[tail]);
      tell('prefill', { done: total, total });
    }
    let plan = retained?.plan;
    if (!this.stopped && !plan && ids[tail] === ASSISTANT) {
      const current = engine.lastPlan();
      if (current) {
        const { register, active, forced, ...heads } = current;
        const event = { forced };
        for (const [head, value] of Object.entries(heads)) event[head] = value && typeof value === 'object' ? { top: value.top, p: value.p } : value;
        const user = ids.lastIndexOf(USER);
        plan = { ...event, pick: user < 0 ? [] : engine.lastPick().slice(0, tail - user - 1) };
        const selected = plan.forced?.decision ?? plan.decision?.top;
        const decisionNames = planClasses(engine).decision || PLAN_CLASSES.decision;
        if (['chart', 'design', 'convert', 'timer', 'compute'].includes(decisionNames[selected]) &&
            Number.isFinite(plan.decision?.p?.[plan.decision.top]) && plan.decision.p[plan.decision.top] < 0.45) plan.lowConfidence = true;
      }
    }
    if (!this.stopped && ids[tail] === ASSISTANT && this.hasCtrl) {
      engine.ctrlReset?.();
      engine.ctrlConfigure?.(controller);
    }
    const telemetry = () => {
      const ctrl = this.hasCtrl && typeof engine.ctrlInfo === 'function' ? engine.ctrlInfo() : null;
      return ctrl ? { ctrl: Object.fromEntries(['entropy', 'surprise', 'mirostatMu', 'maxProb', 'dryHits', 'degeneracy'].map((key, i) => [key, ctrl[i]])) } : {};
    };
    if (!this.stopped && plan) tell('plan', { ...plan, ...telemetry() });
    const decision = plan?.decision;
    const shouldHold = decision && hold?.decision.includes(decision.top) && decision.p[decision.top] >= hold.min;
    const decoder = new TextDecoder();
    const generated = [];
    const began = performance.now();
    let reason = 'limit', text = '', lpSum = 0, lpMin = 0, lpCount = 0, cut = -1;
    const emitToken = (id, lp, forced, echoes = engine.lastEcho()) => {
      const piece = decoder.decode(tok.pieces[id], { stream: true });
      text += piece;
      const echo = echoes.reduce((best, e) => (!best || e.weight > best.weight ? e : best), null);
      tell('token', {
        id, text: piece, lp, ...(forced ? { forced: true } : {}), ...telemetry(),
        ...(echo && echo.weight >= ECHO_THRESHOLD && live.tokens[echo.position] === id ? { echo: { position: echo.position, weight: echo.weight } } : {}),
      });
    };
    if (this.stopped) {
      reason = 'stop';
      live.held = retained ?? undefined;
    } else if (shouldHold) {
      reason = 'held';
      live.held = retained ?? { logits: Float32Array.from(logits), echo: engine.lastEcho(), plan };
    } else {
      // A forced reply start: the model reads it as its own words and continues from there.
      for (const id of rules.prefix) {
        emitToken(id, 0, true);
        generated.push(id);
        logits = engine.step(id, true);
        live.tokens.push(id);
      }
      for (let i = 0; i < limit; i++) {
        // The model's own probabilities, before any steering, measure its confidence.
        const base = rules.steer.active ? Float32Array.from(logits) : logits;
        if (rules.steer.active) rules.steer.apply(logits, generated);
        if (i < floor) logits[END] = -1e9;
        const id = sampleToken(logits, generated, this.hasCtrl ? controller : options, random, this.hasCtrl ? engine : null);
        const lp = id === END ? 0 : logProb(base, id);
        if (id === END) {
          engine.step(id, false);
          live.tokens.push(id);
          reason = 'end';
          break;
        }
        const piece = decoder.decode(tok.pieces[id], { stream: true });
        // A new sentence or line that the stop rule does not allow is never written.
        if ((rules.stop.sentences && /^\s/.test(piece) && sentenceEnds(text + piece.slice(0, 1)) >= rules.stop.sentences) ||
            (rules.stop.newline && piece.includes('\n') && text.trim())) {
          reason = 'rule';
          break;
        }
        generated.push(id);
        emitToken(id, lp, false, i === 0 && retained && !rules.prefix.length ? retained.echo : engine.lastEcho());
        lpSum += lp; lpCount++; lpMin = Math.min(lpMin, lp);
        const last = i + 1 === limit;
        logits = engine.step(id, !last);
        live.tokens.push(id);
        if (this.stopped) {
          reason = 'stop';
          break;
        }
        if ((i & 3) === 3 && (cut = loopAt(generated)) >= 0) {
          reason = 'loop';
          break;
        }
        await this.breathe();
      }
    }
    const ms = performance.now() - began;
    tell('done', {
      reason,
      generated: generated.length,
      prefilled: total,
      reused,
      ms,
      tokPerSec: generated.length > 1 ? (generated.length * 1000) / ms : 0,
      position: engine.position,
      ...(lpCount ? { lp: { mean: lpSum / lpCount, min: lpMin, n: lpCount } } : {}),
      ...(cut >= 0 ? { loop: { at: cut, text: tok.decode(generated.slice(0, cut)) } } : {}),
      ...telemetry(),
    });
  }

  snapshot(session) {
    const { live, engine } = this;
    let snap;
    if (live?.session === session) {
      snap = engine.snapshot();
      if (live.tokens) this.remember(session, live.tokens.slice(), snap.slice(0), live.held);
    } else if (this.stored.get(session)) snap = this.stored.get(session).at(-1).snap.slice(0);
    else throw Error('This session has no state to save.');
    this.emit('snapshot', { session, bytes: snap, position: new Uint32Array(snap, 0, 3)[2] }, [snap]);
  }

  restore(session, bytes) {
    if (!(bytes instanceof ArrayBuffer)) throw Error('A snapshot must be an ArrayBuffer.');
    const { engine } = this;
    this.park();
    engine.restore(bytes);
    const tokens = engine.tokensOf(bytes);
    this.live = { session, tokens };
    if (tokens) this.remember(session, tokens.slice(), bytes);
    this.emit('restored', { session, position: engine.position });
  }

  stepAll(ids, onStep) {
    const { engine } = this;
    this.checkIds(ids);
    this.park();
    engine.reset();
    if (!onStep) return engine.feed(ids, true);
    let logits;
    ids.forEach((id, i) => {
      logits = engine.step(id, i === ids.length - 1);
      onStep(i);
    });
    return logits;
  }

  predict({ ids, target }) {
    const logits = this.stepAll(ids);
    let peak = -Infinity;
    for (const v of logits) peak = Math.max(peak, v);
    let sum = 0;
    for (const v of logits) sum += Math.exp(v - peak);
    const p = (id) => Math.exp(logits[id] - peak) / sum;
    const top = Array.from(logits.keys())
      .sort((a, b) => logits[b] - logits[a])
      .slice(0, 5)
      .map((id) => ({ id, text: this.tok.decode([id]), p: p(id) }));
    const hit = Number.isInteger(target) && target >= 0 && target < logits.length;
    this.emit('predicted', { top, target: { p: hit ? p(target) : 0, loss: hit ? Math.log(sum) - (logits[target] - peak) : Infinity } });
  }

  trace({ ids }) {
    const steps = [];
    const { engine } = this;
    this.stepAll(ids, () => steps.push({ echo: engine.lastEcho(), null: engine.echoNull, delta: engine.deltaTiles() }));
    this.emit('traced', { steps });
  }

  sense({ id, rows }) {
    const { engine } = this;
    const width = engine.senseWidth;
    if (!width) throw Error('The loaded model does not support Sense.');
    if (!Array.isArray(rows)) throw Error('Sense rows must be a list.');
    const vectors = new Float32Array(rows.length * width), lang = new Float32Array(rows.length * 2);
    for (let i = 0; i < rows.length; i++) {
      const row = engine.sense(rows[i]);
      vectors.set(row.vector, i * width);
      lang.set(row.lang, i * 2);
    }
    this.emit('sensed', { id, width, vectors, lang }, [vectors.buffer, lang.buffer]);
  }
}
