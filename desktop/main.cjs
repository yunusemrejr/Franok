const { app, BrowserWindow, protocol, net, shell, session } = require('electron');
const path = require('node:path'),
  fs = require('node:fs'),
  fsp = fs.promises;
const { createHash, randomUUID } = require('node:crypto');
const { execFile } = require('node:child_process');
const os = require('node:os');
const { Readable } = require('node:stream');
const { pathToFileURL } = require('node:url');
const root = path.resolve(__dirname, '..'),
  web = path.join(root, 'web');
const WEIGHT_FORMATS = ['q4', 'q8', 'f16', 'f32'];
const MODEL_ID_RE = /^[a-z0-9-]+$/;

function parseWeightRoute(name) {
  if (typeof name !== 'string') return null;
  let m = /^weights\/([a-z0-9-]+)\.(q4|q8|f16|f32)$/.exec(name);
  if (m) return { modelId: m[1], format: m[2] };
  m = /^weights\.(q4|q8|f16|f32)$/.exec(name);
  if (m) return { modelId: null, format: m[1] };
  return null;
}

function findLocalFranok1() {
  const home = os.homedir();
  const ggufName = 'Franok-1-255M-L3-A215M-MTP-Instruct-Q4_K_M.gguf';
  const ggufCandidates = [
    path.join(root, 'work', 'franok1', 'out', ggufName),
    ...(app ? [path.join(app.getPath('userData'), 'weights', ggufName)] : []),
  ];
  const gguf = ggufCandidates.find((p) => fs.existsSync(p)) || null;
  const cliCandidates = [
    process.env.FRANOK1_LLAMA_CLI,
    path.join(home, '.local', 'lib', 'franok1', 'llama-cli'),
    '/tmp/llama.cpp/build/bin/llama-cli',
    '/usr/local/bin/llama-cli',
    '/usr/bin/llama-cli',
  ].filter(Boolean);
  const cli = cliCandidates.find((p) => fs.existsSync(p)) || null;
  return { gguf, cli, available: Boolean(gguf && cli) };
}

function cleanLlamaOutput(raw) {
  let text = String(raw || '');
  const marker = '<|assistant|>';
  const idx = text.lastIndexOf(marker);
  if (idx >= 0) text = text.slice(idx + marker.length);
  for (const stop of ['\n[ Prompt:', '\nExiting...']) {
    const cut = text.indexOf(stop);
    if (cut >= 0) text = text.slice(0, cut);
  }
  text = text.trim();
  if (text.endsWith('<|end|>')) text = text.slice(0, -'<|end|>'.length).trimEnd();
  return text;
}

function runLocalFranok1(turns, maxTokens = 128, temp = 0.6) {
  const { gguf, cli, available } = findLocalFranok1();
  if (!available) return Promise.reject(Error('Local Franok-1 GGUF or llama-cli not found.'));
  let prompt = '<|bos|>';
  for (const t of Array.isArray(turns) ? turns.slice(-8) : []) {
    if (!t || typeof t.text !== 'string' || !t.text.trim()) continue;
    prompt += (t.role === 'assistant' ? '<|assistant|>' : '<|user|>') + t.text.trim() + '<|end|>';
  }
  prompt += '<|assistant|>';
  const env = { ...process.env };
  const cliDir = path.dirname(cli);
  env.LD_LIBRARY_PATH = env.LD_LIBRARY_PATH ? `${cliDir}:${env.LD_LIBRARY_PATH}` : cliDir;
  const started = Date.now();
  const nTok = Math.max(8, Math.min(512, Number(maxTokens) || 128));
  const temperature = Math.max(0, Math.min(1.5, Number.isFinite(Number(temp)) ? Number(temp) : 0.6));
  return new Promise((resolve, reject) => {
    execFile(
      cli,
      [
        '-ngl', '0', '-t', '6', '-m', gguf, '-c', '16384', '-ctk', 'q8_0', '-ctv', 'q8_0',
        '-n', String(nTok), '-p', prompt, '--temp', String(temperature),
        '--no-display-prompt', '--simple-io', '--special', '--color', 'off', '-st',
      ],
      { env, timeout: 120000, maxBuffer: 4 * 1024 * 1024 },
      (err, stdout, stderr) => {
        if (err) return reject(Error((stderr || err.message || 'llama-cli failed').slice(-800)));
        const elapsedMs = Date.now() - started;
        const m = /Generation:\s*([0-9.]+)\s*t\/s/.exec(stdout + '\n' + stderr);
        resolve({
          text: cleanLlamaOutput(stdout),
          tokensPerSecond: m ? Number(m[1]) : null,
          elapsedMs,
        });
      },
    );
  });
}

function rewriteRelease(raw) {
  const build = structuredClone(raw || {});
  build.native = true;
  const local1 = findLocalFranok1();
  build.localEdge = {
    id: 'franok-1-255m',
    name: 'Franok-1 255M',
    role: 'Local GGUF · 16K ctx',
    available: local1.available,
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
    backgroundColor: '#f3f6f9',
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
          if (name === 'api/franok1' && req.method === 'POST') {
            const body = await req.json().catch(() => ({}));
            const result = await runLocalFranok1(body.turns, body.maxTokens, body.temperature);
            return Response.json(result);
          }
          if (req.method !== 'GET') return new Response('Missing', { status: 404 });
          if (name === 'release.json') return Response.json(rewriteRelease(release()));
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

module.exports = { parseWeightRoute, rewriteRelease, resolveAsset, resolveManifestPath };
