"""Exercise Franok 0.6 in Chrome; worker responses are mocked unless --real is set."""
import argparse
import json
from functools import partial
from urllib.parse import urlsplit
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from playwright.sync_api import sync_playwright, expect

WEB = Path(__file__).resolve().parents[1] / 'web'
MOCK = '''
const send = (type, payload = {}) => postMessage({type, ...payload});
const saved = new Map();
let stop = false;
onmessage = async ({data: d}) => {
 const {type, ids, session} = d;
 switch (type) {
  case 'load': send('download', {pct: 40}); send('ready', {format:d.format, relaxed:false}); break;
  case 'stop': stop = true; break;
  case 'snapshot': {
   const seq = saved.get(session);
   send('snapshot', {session, position:seq.length, bytes:Uint16Array.from(seq).buffer}); break;
  }
  case 'restore': {
   const seq = Array.from(new Uint16Array(d.bytes)); saved.set(session, seq);
   send('restored', {session, position:seq.length}); break;
  }
  case 'trace': send('traced', {steps:ids.map((id, i) => {
   const p = i ? ids.lastIndexOf(id, i - 1) : -1;
   const delta = Array.from({length:64}, (_, j) => i * Math.exp(-(((j%8-i%8)**2 + (Math.floor(j/8)-4)**2)/7)));
   return {echo:p >= 0 ? [{slot:0, position:p+1, weight:.65}] : [], null:p >= 0 ? .35 : 1, delta};
  })}); break;
  case 'predict': send('predicted', {top:[{id:31,text:' next',p:.45}],target:{p:.32,loss:1.14}}); break;
  case 'generate': {
   if (d.temperature === 1.5) { send('error', {message:'The local runtime could not finish.'}); break; }
   stop = false;
   if (ids[0] !== 1 || ids.at(-1) !== 4 || ids.some((i) => !Number.isInteger(i))) {
    send('error', {message:'Invalid prompt framing'}); break;
   }
   const before = saved.get(session) || [];
   const reused = before.every((id, i) => ids[i] === id) ? before.length : 0;
   const remaining = ids.length - reused;
   send('prefill', {done:remaining,total:remaining});
   const position = ids.indexOf(3) + 1, generated = [] ;
   for (const [id,text] of [[ids[position],'The name'],[32,' is'],[33,' İpek'],[34,'.']]) {
    await new Promise((resolve) => setTimeout(resolve, 600));
    if (stop) break;
    generated.push(id);
    send('token', {id,text, ...(generated.length === 1 ? {echo:{position,weight:.7}} : {})});
   }
   const full = [...ids,...generated,2]; saved.set(session,full);
   send('done', {reason:stop?'stop':'end',generated:generated.length,prefilled:remaining,reused,ms:700,tokPerSec:5.7,position:full.length});
   break;
  }
 }
};
'''

def install_mock(context):
    context.route('**/worker.mjs', lambda route: route.fulfill(content_type='text/javascript', body=MOCK))

class FixtureServer(SimpleHTTPRequestHandler):
    manifest = None
    assets = {}

    def log_message(self, *args):
        pass

    def translate_path(self, path):
        asset = self.assets.get(urlsplit(path).path)
        return str(asset) if asset else super().translate_path(path)

    def do_GET(self):
        if self.manifest and urlsplit(self.path).path == '/release.json':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(self.manifest)))
            self.end_headers()
            self.wfile.write(self.manifest)
        else:
            super().do_GET()

    @classmethod
    def set_fixture(cls, folder):
        release = json.loads((WEB / 'release.json').read_text())
        release['revision'] = 'local-random-test'
        for fmt in ('q4', 'q8'):
            name, weights = f'model-{fmt}.json', f'model.{fmt}'
            spec = json.loads((folder / name).read_text())
            if not (folder / weights).is_file():
                raise FileNotFoundError(folder / weights)
            cls.assets[f'/fixture/{name}'] = folder / name
            cls.assets[f'/fixture/{weights}'] = folder / weights
            release['formats'][fmt] = dict(manifest=f'./fixture/{name}', url=f'./fixture/{weights}',
                                           bytes=spec['bytes'], sha256=spec['sha256'])
        cls.manifest = json.dumps(release).encode()


OBSERVE_WORKER = '''
window.modelEvents = [];
window.Worker = class extends Worker {
    constructor(url, options) {
        super(url, options);
        if (new URL(url, location.href).pathname.endsWith('/worker.mjs')) {
            this.addEventListener('message', ({data: d}) => {
                const {bytes, ...rest} = d;
                window.modelEvents.push(rest);
                window.previousModelEvent = rest;
            });
        }
    }
};
'''


def verify(page, url, output, prefix, real):
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.add_init_script(OBSERVE_WORKER)
    page.goto(url, wait_until='domcontentloaded')
    send = page.locator('#send')
    expect(send).to_be_enabled()
    assert page.locator('html').get_attribute('data-theme') == prefix.split('-')[-1]
    logo = page.locator('.brand img')
    assert logo.get_attribute('src') == './cup.svg'
    def capture(name):
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), name
        assert page.locator('#workspace').evaluate('el => el.scrollWidth <= el.clientWidth'), name
        page.screenshot(path=output / f'{prefix}-{name}.png', animations='disabled')
    def enter(text):
        page.locator('#draft').fill(text)
        send.click()
    def wait():
        expect(send).to_be_enabled(timeout=150000 if real else 12000)
    capture('empty')
    page.locator('#controls').click()
    page.locator('#tokens').fill('24' if real else '42')
    capture('controls')
    page.get_by_role('button', name='Save controls').click()
    repeated = 'The name is İpek. The name is İpek.'
    enter(repeated if real else 'The name is İpek. ' + 'Write a reply. ' * 150)
    expect(page.locator('#session-speed')).to_be_visible(timeout=90000)
    expect(page.locator('#stop')).to_be_enabled()
    capture('streaming')
    wait()
    expect(page.locator('.message.assistant .body').last).not_to_be_empty()
    expect(page.locator('#snapshot-status')).to_have_text('State saved on this device')
    assert page.evaluate("modelEvents.some(e => e.type === 'snapshot' && e.position > 0)")
    capture('long-session')
    if not real:
        assert int(page.locator('#session-position').inner_text().replace(',', '')) > 512
        page.get_by_role('button', name='The name — copied from turn 1').click()
        expect(page.locator('#turn-0')).to_be_focused()
        capture('echo-jump')
    page.reload()
    expect(page.locator('.message.assistant .body').last).not_to_be_empty()
    capture('reloaded')
    enter(repeated if real else 'Remind me of the name.')
    page.wait_for_function("modelEvents.some(e => e.type === 'restored' && e.position > 0)", timeout=90000)
    if real:
        expect(page.locator('#turn-3 .echo-pointer').first).to_be_visible(timeout=20000)
        page.locator('#stop').click()
    wait()
    expect(page.locator('.message.assistant')).to_have_count(2)
    if real:
        done = page.evaluate("modelEvents.find(e => e.type === 'done')")
        assert done['reason'] == 'stop', done
        print(f"  restored; reused {done['reused']} tokens, prefilled {done['prefilled']}", flush=True)
        capture('stopped-restored')
        pointers = page.locator('#turn-3 .echo-pointer')
        expect(pointers.first).to_be_visible()
        source = int(pointers.first.get_attribute('title').split()[-1]) - 1
        assert source < 3
        pointers.first.click()
        expect(page.locator(f'#turn-{source}')).to_be_focused()
        capture('echo-jump')
    page.locator('#find').click()
    page.locator('#query').fill('İpek')
    capture('search')
    page.locator('#matches button', has_text='Turn 1 ·').first.click()
    expect(page.locator('#turn-0')).to_be_focused()
    if not real:
        page.locator('#controls').click()
        page.locator('#temp').fill('1.5')
        page.get_by_role('button', name='Save controls').click()
        enter('Try once more.')
        wait()
        expect(page.locator('#status')).to_have_text('The local runtime could not finish.')
        capture('error')
    page.locator('#architecture').click()
    capture('trace-empty')
    page.locator('#run-trace').click()
    expect(page.locator('#trace-result')).to_be_visible(timeout=150000 if real else 8000)
    assert page.locator('#echo-arcs .trace-arc').count()
    slide = page.locator('#trace-position')
    index = slide.input_value()
    slide.focus()
    slide.press('ArrowLeft')
    expect(slide).to_have_value(str(int(index) - 1))
    slide.press('ArrowRight')
    expect(slide).to_have_value(index)
    graph = page.locator('#echo-arcs')
    assert graph.bounding_box()['width'] >= 280
    band = page.locator('#window-band').bounding_box()
    assert abs(band['width'] - graph.bounding_box()['width']) <= 1, band
    matrix = page.locator('#delta-matrix').bounding_box()
    assert matrix['width'] >= 64 and abs(matrix['width'] - matrix['height']) <= 1, matrix
    graph.scroll_into_view_if_needed()
    if not real:
        slide.fill(str(int(slide.get_attribute('max')) // 2))
        expect(page.locator('#trace-echo')).to_have_text('No earlier match')
        capture('trace-mid')
        slide.fill(index)
    capture('trace')
    if not real:
        expect(page.locator('#delta-matrix')).to_have_attribute('data-measured', '')
        expect(page.locator('#tracePieces [data-match]').first).to_be_attached()
        expect(page.locator('#tracePieces [data-value]').first).to_be_attached()
        slide.press('Home')
        expect(page.locator('#trace-echo')).to_have_text('No earlier match')
        slide.press('End')
        expect(page.locator('#predictPiece')).to_be_disabled()
        slide.fill(index)
    page.locator('#predictPiece').press('Enter')
    expect(page.locator('#predictionNote')).to_contain_text('Actual next token:', timeout=35000 if real else 5000)
    capture('predict')
    page.get_by_role('button', name='Downloads', exact=True).click()
    expect(page.get_by_role('heading', name='Franok for Ubuntu')).to_be_visible()
    expect(page.locator('#weightfiles > *')).to_have_count(2)
    capture('downloads')
    if real and urlsplit(url).hostname == '127.0.0.1':
        page.evaluate("async () => { for (const key of await caches.keys()) await caches.delete(key); }")
        page.route('**/fixture/model.q*', lambda route: route.fulfill(status=404, body='Missing weights'))
        page.goto(url)
        enter('Show the missing model error.')
        expect(page.locator('#status')).to_have_text('Model download returned HTTP 404.', timeout=30000)
        capture('error')
    assert not errors, errors

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path, nargs='?', default=Path('/tmp/franok-browser'))
    parser.add_argument('--url')
    parser.add_argument('--real', action='store_true')
    parser.add_argument('--fixture', type=Path, default=Path('/tmp/franok-bench-06'))
    parser.add_argument('--width', type=int, choices=(360, 1440))
    parser.add_argument('--theme', choices=('light', 'dark'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    server = None
    url = args.url
    if not url:
        if args.real:
            FixtureServer.set_fixture(args.fixture.resolve())
        server = ThreadingHTTPServer(('127.0.0.1', 0), partial(FixtureServer, directory=WEB))
        Thread(target=server.serve_forever, daemon=True).start()
        url = f'http://127.0.0.1:{server.server_port}/'
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True)
            for width, height in [(360, 780), (1440, 900)]:
                if args.width and args.width != width:
                    continue
                for theme in [args.theme] if args.theme else ['light', 'dark']:
                    context = browser.new_context(viewport=dict(width=width, height=height), color_scheme=theme,
                                                  reduced_motion='reduce' if width == 360 else 'no-preference',
                                                  is_mobile=width == 360, has_touch=width == 360,
                                                  user_agent=('Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 Chrome/120.0.0.0 Mobile Safari/537.36'
                                                              if width == 360 else None))
                    if not args.real:
                        install_mock(context)
                    verify(context.new_page(), url, args.output, f'{width}-{theme}', args.real)
                    print(f'{width}×{height} {theme}: passed', flush=True)
                    context.close()
            browser.close()
    finally:
        if server:
            server.shutdown()
            server.server_close()
