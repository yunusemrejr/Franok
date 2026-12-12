const { app, BrowserWindow, protocol, net, shell, session } = require('electron');
const path = require('node:path'),
  fs = require('node:fs'),
  fsp = fs.promises;
const { createHash, randomUUID } = require('node:crypto');
const { Franok1Runtime } = require('./franok1_runtime.cjs');
const { Readable } = require('node:stream');
const { pathToFileURL } = require('node:url');
const root = path.resolve(__dirname, '..'),
  web = path.join(root, 'web');
const WEIGHT_FORMATS = ['q4', 'q8', 'f16', 'f32'];
const MODEL_ID_RE = /^[a-z0-9-]+$/;
const EDGE_ID = 'franok-1-255m';
const EDGE_REPO = 'Franok-1-255M-L3-A215M-MTP-Instruct';
const EDGE_FILE = EDGE_REPO + '-Q4_K_M.gguf';
let installingEdge = null;

function parseWeightRoute(name) {
  if (typeof name !== 'string') return null;
  let m = /^weights\/([a-z0-9-]+)\.(q4|q8|f16|f32)$/.exec(name);
  if (m) return { modelId: m[1], format: m[2] };
  m = /^weights\.(q4|q8|f16|f32)$/.exec(name);
  if (m) return { modelId: null, format: m[1] };
  return null;
}

const franok1 = new Franok1Runtime(
  () => (app ? path.join(app.getPath('userData'), 'weights') : null),
  () => edgeAsset(release()),
);

function edgeAsset(build) {
  if (!Array.isArray(build?.edgeModels)) return null;
  const asset = build.edgeModels.find(model => model?.id === EDGE_ID)?.gguf;
  if (asset?.file !== EDGE_FILE || !/^[a-f0-9]{64}$/.test(asset.sha256) ||
    !Number.isSafeInteger(asset.bytes) || asset.bytes < 4 || asset.bytes > 500_000_000) return null;
  let url;
  try { url = new URL(asset.url); } catch { return null; }
  const prefix = '/yunusemrejr/' + EDGE_REPO + '/resolve/';
  if (url.origin !== 'https://huggingface.co' || url.username || url.password || url.search || url.hash ||
    !url.pathname.startsWith(prefix)) return null;
  const [revision, file, extra] = url.pathname.slice(prefix.length).split('/');
  if (!/^[a-f0-9]{40}$/.test(revision) || file !== EDGE_FILE || extra !== undefined) return null;
  return asset;
}

async function rewriteRelease(raw) {
  const build = structuredClone(raw || {});
  build.native = true;
  const local1 = await franok1.status();
  const asset = edgeAsset(build);
  build.localEdge = {
    id: EDGE_ID,
    name: 'Franok-1 255M',
    role: 'Local GGUF · 16K ctx',
    available: local1.available,
    streaming: true,
    backend: local1.backend,
    previous: local1.previous,
    canInstall: !!asset && local1.engineAvailable && (!local1.available || local1.previous),
    downloadBytes: asset?.bytes ?? null,
  };
  const models = build.models && typeof build.models === 'object' && !Array.isArray(build.models) ? build.models : null;
  if (models && Object.keys(models).length) {
    for (const [modelId, spec] of Object.entries(models)) {
      if (!MODEL_ID_RE.test(modelId) || !spec || typeof spec !== 'object') continue;
      for (const fmt of WEIGHT_FORMATS) {
        if (spec.formats?.[fmt]) {
          const a = spec.formats[fmt];
          if (!a.publicUrl) a.publicUrl = a.url;
          a.url = './weights/' + modelId + '.' + fmt;
        }
      }
    }
    if (build.formats && typeof build.formats === 'object') {
      for (const fmt of WEIGHT_FORMATS) {
        if (build.formats[fmt]) {
          const a = build.formats[fmt];
          if (!a.publicUrl) a.publicUrl = a.url;
          a.url = './weights.' + fmt;
        }
      }
    }
  } else {
    build.default = build.formats?.q8 ? 'q8' : 'q4';
    for (const fmt of WEIGHT_FORMATS) {
      if (build.formats?.[fmt]) {
        const a = build.formats[fmt];
        if (!a.publicUrl) a.publicUrl = a.url;
        a.url = './weights.' + fmt;
      }
    }
  }
  return build;
}

async function downloadEdge(asset, dir, fetchAsset) {
  const dest = path.join(dir, EDGE_FILE);
  const tmp = dest + '.' + randomUUID() + '.part';
  await fsp.mkdir(dir, { recursive: true });
  const signal = AbortSignal.timeout(15 * 60 * 1000);
  const response = await fetchAsset(asset.url, { signal });
  if (!response.ok || !response.body) throw Error('Franok-1 download unavailable');
  const hash = createHash('sha256');
  let bytes = 0;
  let file;
  try {
    file = await fsp.open(tmp, 'wx', 0o600);
    for await (const chunk of response.body) {
      bytes += chunk.length;
      if (bytes > asset.bytes) throw Error('Franok-1 download has the wrong size');
      hash.update(chunk);
      await file.writeFile(chunk);
    }
    if (bytes !== asset.bytes || hash.digest('hex') !== asset.sha256) throw Error('Franok-1 download failed integrity verification');
    await file.close();
    file = null;
    await fsp.rename(tmp, dest);
  } finally {
    await file?.close();
    await fsp.rm(tmp, { force: true });
  }
}

async function installEdge() {
  const asset = edgeAsset(release());
  const local = await franok1.status();
  if (!asset || !local.engineAvailable) throw Error('Franok-1 native runtime is unavailable');
  if (!local.available || local.previous) {
    installingEdge ??= downloadEdge(asset, path.join(app.getPath('userData'), 'weights', asset.sha256), (url, options) => net.fetch(url, options))
      .finally(() => { installingEdge = null; });
    await installingEdge;
    const result = await franok1.status();
    if (!result.available || result.previous) throw Error('Updated weights are unavailable');
    return result;
  }
  return local;
}

function resolveAsset(build, modelId, format) {
  if (!WEIGHT_FORMATS.includes(format)) return null;
  if (modelId) {
    if (!MODEL_ID_RE.test(modelId)) return null;
    return Object.hasOwn(build?.models || {}, modelId) ? build.models[modelId]?.formats?.[format] || null : null;
  }
  if (build?.formats?.[format]) return build.formats[format];
  if (build?.models && typeof build.models === 'object') {
    const defId =
      build.defaultModel && Object.hasOwn(build.models, build.defaultModel)
        ? build.defaultModel
        : Object.keys(build.models)[0];
    return defId ? build.models[defId]?.formats?.[format] || null : null;
  }
  return null;
}

function resolveManifestPath(webDir, manifestRel) {
  if (typeof manifestRel !== 'string' || !manifestRel) return null;
  const base = path.resolve(webDir);
  const resolved = path.resolve(base, manifestRel);
  if (!resolved.startsWith(base + path.sep)) return null;
  return resolved;
}

if (app && protocol) {
  app.setName('Franok');
  app.setDesktopName('franok.desktop');
  app.enableSandbox();
  protocol.registerSchemesAsPrivileged([
    {
      scheme: 'franok',
      privileges: {
        standard: true,
        secure: true,
        supportFetchAPI: true,
        corsEnabled: true,
        stream: true,
        codeCache: true,
      },
    },
  ]);
}
const external = new Set([
  'github.com',
  'huggingface.co',
  'www.modelscope.ai',
  'franok.yunusemrevurgun.com',
  'www.youtube.com',
  'youtu.be',
]);
const types = {
  '.mjs': 'text/javascript',
  '.css': 'text/css',
  '.html': 'text/html',
  '.webp': 'image/webp',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm',
  '.bin': 'application/octet-stream',
  '.safetensors': 'application/octet-stream',
  '.json': 'application/json',
  '.woff2': 'font/woff2',
  '.vtt': 'text/vtt',
  '.mp4': 'video/mp4',
};
const csp =
  "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; worker-src 'self'; connect-src 'self' https://huggingface.co https://*.hf.co; media-src 'self' https://franok.yunusemrevurgun.com; img-src 'self' https://franok.yunusemrevurgun.com; font-src 'self'; object-src 'none'; base-uri 'none'";
// Cross-origin isolation for the app pages and their workers (SharedArrayBuffer for the compute threads).
const isolation = { 'cross-origin-opener-policy': 'same-origin', 'cross-origin-embedder-policy': 'require-corp' };
let win;
const release = () => JSON.parse(fs.readFileSync(path.join(web, 'release.json'), 'utf8'));
function externalUrl(href) {
  try {
    const u = new URL(href);
    return u.protocol === 'https:' && external.has(u.hostname);
  } catch {
    return false;
  }
}
async function videoFile(file, range) {
  const { size } = await fsp.stat(file);
  const headers = { 'content-type': 'video/mp4', 'accept-ranges': 'bytes' };
  let start = 0,
    end = size - 1;
  if (range) {
    const match = /^bytes=(\d*)-(\d*)$/.exec(range);
    if (!match || !(match[1] || match[2]))
      return new Response(null, { status: 416, headers: { 'content-range': 'bytes */' + size } });
    if (match[1]) {
      start = Number(match[1]);
      if (match[2]) end = Math.min(end, Number(match[2]));
    } else start = Math.max(0, size - Number(match[2]));
    if (start > end || start >= size)
      return new Response(null, { status: 416, headers: { 'content-range': 'bytes */' + size } });
    headers['content-range'] = 'bytes ' + start + '-' + end + '/' + size;
  }
  headers['content-length'] = String(end - start + 1);
  return new Response(Readable.toWeb(fs.createReadStream(file, { start, end })), {
    status: range ? 206 : 200,
    headers,
  });
}
function show() {
  if (win) {
    if (win.isMinimized()) win.restore();
    win.show();
    win.focus();
    return;
  }
  win = new BrowserWindow({
    title: 'Franok — a language model that runs on your device',
    width: 1200,
    height: 830,
    minWidth: 360,
    minHeight: 420,
    backgroundColor: '#fbfaf8',
    icon: path.join(root, 'desktop', 'franok.png'),
    autoHideMenuBar: true,
    webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false },
  });
  win.setMenu(null);
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (externalUrl(url)) shell.openExternal(url);
    return { action: 'deny' };
  });
  win.webContents.on('will-navigate', (e, url) => {
    if (new URL(url).origin === new URL('franok://app/').origin && url.startsWith('franok://app/')) return;
    e.preventDefault();
    if (externalUrl(url)) shell.openExternal(url);
  });
  win.on('closed', () => (win = null));
  win.loadURL('franok://app/index.html');
}
async function weights(modelId, format) {
  const build = release(),
    meta = resolveAsset(build, modelId, format);
  if (!meta) return new Response('Unknown model', { status: 404 });
  const manifestPath = resolveManifestPath(web, meta.manifest);
  if (
    !manifestPath ||
    !fs.existsSync(manifestPath) ||
    !fs.realpathSync(manifestPath).startsWith(fs.realpathSync(web) + path.sep)
  )
    return new Response('Missing manifest', { status: 404 });
  const manifest = JSON.parse(await fsp.readFile(manifestPath, 'utf8'));
  if (!/^[0-9a-f]{64}$/i.test(manifest.sha256) || !Number.isSafeInteger(manifest.bytes) || manifest.bytes <= 0)
    throw Error('Invalid model manifest');
  const dir = path.join(app.getPath('userData'), 'weights'),
    dest = path.join(dir, manifest.sha256 + '.' + format);
  await fsp.mkdir(dir, { recursive: true });
  const localFiles = [dest];
  if (!app.isPackaged) {
    const work = path.join(root, 'work');
    const seenDirs = new Set();
    const checkDir = async (exported) => {
      if (seenDirs.has(exported)) return;
      seenDirs.add(exported);
      const index = await fsp
        .readFile(path.join(exported, path.basename(meta.manifest)), 'utf8')
        .then(JSON.parse)
        .catch(() => null);
      if (index?.sha256 === manifest.sha256) localFiles.push(path.join(exported, 'model.' + format));
    };
    if (modelId) await checkDir(path.join(work, 'v2', 'exports', modelId));
    const runs = await fsp.readdir(work, { withFileTypes: true }).catch(() => []);
    for (const entry of runs) {
      if (!entry.isDirectory() || !/^v[0-9]+$/.test(entry.name)) continue;
      const subs = await fsp.readdir(path.join(work, entry.name), { withFileTypes: true }).catch(() => []);
      for (const sub of subs) {
        if (!sub.isDirectory() || !/^export/.test(sub.name)) continue;
        const base = path.join(work, entry.name, sub.name);
        await checkDir(base);
        if (modelId) await checkDir(path.join(base, modelId));
      }
    }
    localFiles.push(path.join(work, 'export', 'model.' + format));
  }
  for (const local of localFiles) {
    const st = await fsp.stat(local).catch(() => null);
    if (!st) continue;
    if (st.size === manifest.bytes) {
      const hash = createHash('sha256');
      for await (const chunk of fs.createReadStream(local)) hash.update(chunk);
      if (hash.digest('hex') === manifest.sha256) return net.fetch(pathToFileURL(local).href);
    }
    if (local === dest) await fsp.rm(dest, { force: true });
  }
  const url = new URL(meta.url);
  if (
    url.protocol !== 'https:' ||
    url.hostname !== 'huggingface.co' ||
    !url.pathname.startsWith('/yunusemrejr/Franok/resolve/')
  )
    throw Error('Invalid release URL');
  const remote = await net.fetch(url.href);
  if (!remote.ok) return new Response('Weight service unavailable', { status: 502 });
  const tmp = dest + '.' + randomUUID() + '.part';
  async function* save() {
    let file;
    const hash = createHash('sha256');
    let n = 0;
    try {
      file = await fsp.open(tmp, 'wx', 0o600);
      for await (const chunk of remote.body) {
        n += chunk.length;
        if (n > manifest.bytes) throw Error('Oversized model transfer');
        hash.update(chunk);
        await file.writeFile(chunk);
        yield chunk;
      }
      await file.close();
      file = null;
      if (n !== manifest.bytes || hash.digest('hex') !== manifest.sha256) throw Error('Invalid model digest');
      await fsp.rename(tmp, dest);
    } finally {
      if (file) await file.close();
      await fsp.rm(tmp, { force: true });
    }
  }
  return new Response(Readable.toWeb(Readable.from(save())), {
    headers: { 'content-type': 'application/octet-stream', 'content-length': String(manifest.bytes) },
  });
}
if (app && protocol) {
  app.on('before-quit', () => franok1.shutdown());
  if (!app.requestSingleInstanceLock()) {
    app.quit();
  } else {
    app.on('second-instance', show);
    app.whenReady().then(() => {
      session.defaultSession.setPermissionRequestHandler((_w, _p, cb) => cb(false));
      protocol.handle('franok', async (req) => {
        try {
          const u = new URL(req.url),
            name = decodeURIComponent(u.pathname.slice(1));
          if (u.hostname !== 'app') return new Response('Missing', { status: 404 });
          if (name === 'api/franok1' || name.startsWith('api/franok1/')) {
            try {
              if (name === 'api/franok1/status' && req.method === 'GET') return Response.json(await franok1.status());
              if (name === 'api/franok1/install' && req.method === 'POST') return Response.json(await installEdge());
              if (name === 'api/franok1/warmup' && req.method === 'POST') return Response.json(await franok1.warmup());
              if ((name === 'api/franok1' || name === 'api/franok1/stream') && req.method === 'POST') {
                const body = await req.json().catch(() => null);
                if (!body || typeof body !== 'object' || !Array.isArray(body.turns)) return Response.json({ error: 'Invalid request body' }, { status: 400 });
                if (!(await franok1.status()).available) return Response.json({ error: 'Local Franok-1 model or runtime unavailable' }, { status: 503 });
                if (name.endsWith('/stream')) return franok1.streamCompletion(body.turns, body, req.signal);
                return Response.json(await franok1.complete(body.turns, body, req.signal));
              }
              return Response.json({ error: 'Unknown Franok-1 route' }, { status: 404 });
            } catch (e) {
              const badRequest = e.name === 'AbortError' || e.code === 'context-length';
              return Response.json({ error: badRequest ? e.message : 'Local Franok-1 runtime unavailable' }, { status: badRequest ? 400 : 503 });
            }
          }
          if (req.method !== 'GET') return new Response('Missing', { status: 404 });
          if (name === 'release.json') return Response.json(await rewriteRelease(release()));
          const route = parseWeightRoute(name);
          if (route) return weights(route.modelId, route.format);
          const file = path.resolve(web, name),
            mime = types[path.extname(file)];
          if (
            !file.startsWith(web + path.sep) ||
            !mime ||
            !fs.existsSync(file) ||
            !fs.realpathSync(file).startsWith(web + path.sep)
          )
            return new Response('Missing', { status: 404 });
          if (mime === 'video/mp4') return videoFile(file, req.headers.get('range'));
          return new Response(await fsp.readFile(file), {
            headers: { 'content-type': mime, 'content-security-policy': csp, ...isolation },
          });
        } catch (e) {
          console.error('Franok resource:', e.message);
          return new Response('Unable to load resource', { status: 500 });
        }
      });
      show();
    });
    app.on('window-all-closed', () => app.quit());
  }
}

process.on('exit', () => franok1.shutdown());

module.exports = { parseWeightRoute, rewriteRelease, resolveAsset, resolveManifestPath, edgeAsset, downloadEdge };
