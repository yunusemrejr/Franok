// Runs the Thread layer (web/thread.mjs) off the page's main thread.
//   { type: 'load', manifest: URL, weights: URL }  -> { type: 'ready', config, bowBias } after the sha256 check
//   { type: 'read', id, history, message }        -> { type: 'read', id, read: { top, probs, carry, bow } }
//   any failure                                    -> { type: 'error', id?, message }
import { createThread } from './thread.mjs';

let thread = null, loading = null;

async function fetchChecked(url, kind) {
  const r = await fetch(url);
  if (!r.ok) throw Error(`Thread ${kind} could not be downloaded (HTTP ${r.status}).`);
  return kind === 'manifest' ? r.json() : r.arrayBuffer();
}

async function load({ manifest, weights }) {
  const [spec, bytes] = await Promise.all([fetchChecked(manifest, 'manifest'), fetchChecked(weights, 'weights')]);
  const digest = [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map((b) => b.toString(16).padStart(2, '0')).join('');
  if (typeof spec.sha256 === 'string' && digest !== spec.sha256) throw Error('Thread weights failed their checksum.');
  thread = createThread(spec, bytes);
  return { config: thread.config };
}

self.onmessage = async ({ data }) => {
  try {
    if (data?.type === 'load') {
      loading ??= load(data);
      const { config } = await loading;
      const bowBias = Float32Array.from(thread.bowBias);
      self.postMessage({ type: 'ready', config, bowBias }, [bowBias.buffer]);
    } else if (data?.type === 'read') {
      if (!thread) throw Error('Thread is not loaded.');
      const r = thread.read({ history: data.history, message: data.message });
      const probs = Float32Array.from(r.probs);
      const carry = Float32Array.from(r.carry);
      const bow = Float32Array.from(r.bow);
      self.postMessage({ type: 'read', id: data.id, read: { top: r.top, probs, carry, bow } }, [probs.buffer, carry.buffer, bow.buffer]);
    } else throw Error('Unknown Thread request.');
  } catch (error) {
    if (data?.type === 'load') loading = null;
    self.postMessage({ type: 'error', id: data?.id, message: error?.message || String(error) });
  }
};
