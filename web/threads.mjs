// Compute thread of the Franok runtime: joins the engine's shared memory and serves matrix jobs until it is terminated.
const port = typeof self === 'undefined' ? (await import('node:worker_threads')).parentPort : null;
const receive = (fn) => (port ? port.once('message', fn) : (self.onmessage = (e) => fn(e.data)));
const send = (message) => (port ? port.postMessage(message) : self.postMessage(message));

receive(async ({ module, memory, id }) => {
  let w;
  try {
    ({ exports: w } = await WebAssembly.instantiate(module, { env: { memory } }));
    w.__stack_pointer.value = w.helper_stack(id);
  } catch (e) {
    return send({ ready: false, error: String(e?.message || e) });
  }
  send({ ready: id });
  w.helper_run();
});
