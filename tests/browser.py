"""Exercise Franok 0.7 in Chrome and save a screenshot of every screen.

The worker is mocked unless --real is set: the mock reads the message with the real tokenizer and answers with a
plausible plan, so every reply shape and every maker can be looked at without the weights.
"""
import re
import argparse
import json
from functools import partial
from urllib.parse import urlsplit
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from playwright.sync_api import sync_playwright, expect

WEB = Path(__file__).resolve().parents[1] / 'web'
MOCK = r'''
import { Tokenizer } from './tokenizer.mjs';
const send = (type, payload = {}) => postMessage({type, ...payload});
const names = {
 intent:['chat','identity','fact','explain','howto','math','code','write','transform','advice','recall','other'],
 decision:['answer','compute','recall','clarify','decline','language','chart','design','convert','timer'],
 format:['line','paragraph','steps','list','code','value'], length:['brief','short','medium','long'],
 tone:['warm','cool','earth','night','vivid','soft'], pick:['none','label','value','topic']};
let tok;
const booted = fetch('./tokenizer.json').then((r) => r.json()).then((j) => { tok = new Tokenizer(j); });
const saved = new Map(), held = new Map();
let stop = false;
const spread = (count, top, p) => Array.from({length:count}, (_, i) => i === top ? p : (1 - p) / (count - 1));
function read(ids) {
 const from = ids.lastIndexOf(3) + 1, body = ids.slice(from, -2), text = tok.decode(body), low = text.toLowerCase();
 const decoder = new TextDecoder(), pieces = body.map((id) => decoder.decode(tok.pieces[id], {stream:true}));
 const is = (pattern) => pattern.test(low);
 const decision = is(/chart|grafik/) ? 'chart' : is(/design|poster|tasarla/) ? 'design' : is(/timer|zamanlay/) ? 'timer'
  : is(/\d\s*(km|kg|mile|°c|lb)\b/) ? 'convert' : is(/\d\s*[×x*+\/-]\s*\d/) ? 'compute' : is(/bonjour|hola/) ? 'language' : 'answer';
 const format = decision !== 'answer' ? 'value' : is(/how |nasıl|steps/) ? 'steps' : is(/list|name three/) ? 'list' : is(/code|function/) ? 'code' : is(/name\b|remind/) ? 'line' : 'paragraph';
 const intent = {chart:'transform', design:'write', timer:'other', convert:'math', compute:'math', language:'other'}[decision]
  || {steps:'howto', list:'fact', code:'code', line:'recall', paragraph:'explain'}[format];
 let topic = false;
 const pick = pieces.map((piece, i) => {
  const word = piece.trim().toLowerCase();
  if (decision === 'design') { if (topic && word && !(topic === 1 && /^(a|an|the)$/.test(word))) { topic = 2; return 3; } if (word === 'for') topic = 1; return 0; }
  if (decision !== 'chart') return 0;
  if (/^\d+$/.test(word)) return 2;
  return i > pieces.findIndex((p) => p.includes(':')) && /^[a-zçğıöşü]+$/.test(word) ? 1 : 0;
 });
 return {decision, format, intent, pick:[...pick, 0], length:format === 'paragraph' || format === 'steps' ? 'short' : 'brief',
  tone:is(/jazz|night/) ? 'night' : 'warm', echo:is(/name\b|remind/)};
}
const replies = {
 line:['The', ' name', ' is', ' İpek', '.'],
 paragraph:['Sunlight', ' is', ' made', ' of', ' every', ' colour', '.', ' Air', ' scatters', ' the', ' short', ' blue', ' waves', ' far', ' more', ' than', ' the', ' long', ' red', ' ones', ',', ' so', ' blue', ' light', ' reaches', ' your', ' eyes', ' from', ' every', ' part', ' of', ' the', ' sky', '.'],
 steps:['1', '.', ' Heat', ' the', ' water', ' to', ' just', ' below', ' boiling', '.', '\n', '2', '.', ' Add', ' two', ' spoons', ' of', ' ground', ' coffee', '.', '\n', '3', '.', ' Pour', ' slowly', ' and', ' wait', ' four', ' minutes', '.'],
 list:['-', ' Ankara', '\n', '-', ' İzmir', '\n', '-', ' Bursa'],
 code:['```', '\n', 'def', ' add', '(a', ',', ' b', '):', '\n', '    return', ' a', ' +', ' b', '\n', '```'],
 value:['42']};
onmessage = async ({data: d}) => {
 await booted;
 const {type, ids, session} = d;
 switch (type) {
  case 'load': send('download', {pct: 40}); send('ready', {format:d.format, relaxed:false, plan:names, sense:true}); break;
  case 'stop': stop = true; break;
  case 'sense': {
   const vectors = new Float32Array(d.rows.length * 96), lang = new Float32Array(d.rows.length * 2);
   d.rows.forEach((row, r) => { let n = 0; for (const id of row) { vectors[r * 96 + id % 96] += 1; n++; }
    const norm = Math.hypot(...vectors.subarray(r * 96, r * 96 + 96)) || 1;
    for (let i = 0; i < 96; i++) vectors[r * 96 + i] /= norm;
    const tr = /[çğıöşü]|nasıl/.test(tok.decode(row.filter((id) => id >= 16))); lang[r * 2] = tr ? .04 : .97; lang[r * 2 + 1] = tr ? .96 : .03; });
   send('sensed', {id:d.id, width:96, vectors, lang}); break;
  }
  case 'snapshot': {
   const seq = saved.get(session) || [];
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
   const key = ids.join(','), resumed = held.get(session) === key;
   const before = saved.get(session) || [];
   const reused = before.every((id, i) => ids[i] === id) ? before.length : 0;
   const remaining = ids.length - reused, plan = read(ids), forced = {};
   if (session === 'franok-scratch' && d.maxTokens === 24) plan.format = 'line';
   if (!resumed) {
    send('prefill', {done:remaining,total:remaining});
    await new Promise((resolve) => setTimeout(resolve, 150));
    const event = {forced, pick:plan.pick};
    for (const head of ['intent', 'decision', 'format', 'length', 'tone']) {
     const top = names[head].indexOf(plan[head]);
     event[head] = {top, p:spread(names[head].length, top, head === 'decision' ? .91 : .78)};
     if (Number.isInteger(d.force?.[head])) { forced[head] = d.force[head]; plan[head] = names[head][d.force[head]]; }
    }
    send('plan', event);
    if (d.hold?.decision.includes(names.decision.indexOf(plan.decision)) && .91 >= d.hold.min) {
     held.set(session, key); saved.set(session, ids);
     send('done', {reason:'held', generated:0, prefilled:remaining, reused, ms:40, tokPerSec:0, position:ids.length}); break;
    }
   } else if (Number.isInteger(d.force?.format)) plan.format = names.format[d.force.format];
   held.delete(session);
   const position = ids.indexOf(3) + 1, generated = [];
   const words = session === 'franok-scratch' && d.maxTokens === 24 ? ['Blue', ' notes', ' after', ' dark'] : replies[plan.format] || replies.paragraph;
   for (const [i, text] of words.slice(0, d.maxTokens).entries()) {
    await new Promise((resolve) => setTimeout(resolve, 90));
    if (stop) break;
    const id = plan.echo && i === 3 ? ids[position + 4] ?? 33 : 40 + i;
    generated.push(id);
    send('token', {id, text, ...(plan.echo && i === 3 ? {echo:{position:position + 4, weight:.7}} : {})});
   }
   const full = [...ids,...generated,2]; saved.set(session,full);
   send('done', {reason:stop?'stop':'end',generated:generated.length,prefilled:remaining,reused,ms:700,tokPerSec:61.4,position:full.length});
   break;
  }
 }
};
'''

def install_mock(context):
    context.route('**/worker.mjs', lambda route: route.fulfill(content_type='text/javascript', body=MOCK))
    if not (WEB / 'make.mjs').exists():  # first look before the makers exist
        context.route('**/make.mjs', lambda route: route.fulfill(content_type='text/javascript', body=
            "export const MAKERS=['chart','design','convert','timer'];export const build=()=>null;export const render=()=>()=>{};export const describe=()=>'';"))
        context.route('**/make.css', lambda route: route.fulfill(content_type='text/css', body=''))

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
        release['revision'] = 'local-test'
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
                const {bytes, vectors, lang, ...rest} = d;
                window.modelEvents.push(rest);
            });
        }
    }
};
'''


PROBE_ONLY = False
REAL_PROBES = [
    ('sum', '18 × 24 + 7'), ('chart', 'Bar chart: tea 12, coffee 30, juice 7'), ('design', 'Design a poster for a jazz night'),
    ('convert', '5 km to miles'), ('timer', 'Set a timer for 3 minutes'), ('steps-tr', 'Kahve nasıl demlenir?'),
    ('chart-tr', 'Sütun grafiği çiz: elma 4, armut 9, kiraz 6'), ('plain-chart', 'What is a bar chart?'),
    ('plain-time', 'Why does time feel slow when I wait?'), ('french', 'Réponds en français, s’il te plaît.')]


def verify(page, url, output, prefix, real, theme):
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.on('console', lambda m: errors.append(m.text) if m.type == 'error' and 'favicon' not in m.text else None)
    page.add_init_script(OBSERVE_WORKER)
    if theme == 'dark':
        page.add_init_script("localStorage.getItem('franok.theme') || localStorage.setItem('franok.theme', 'dark')")
    page.goto(url, wait_until='domcontentloaded')
    send = page.locator('#send')
    expect(send).to_be_enabled()
    assert page.locator('html').get_attribute('data-theme') == theme
    phone = page.viewport_size['width'] < 760
    long_wait = 240000 if real else 15000
    def capture(name, full=False):
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), name
        assert page.locator('#workspace').evaluate('el => el.scrollWidth <= el.clientWidth'), name
        page.screenshot(path=output / f'{prefix}-{name}.png', animations='disabled', full_page=full)
    def enter(text):
        page.locator('#draft').fill(text)
        send.click()
    def wait():
        expect(send).to_be_enabled(timeout=long_wait)
    def last():
        return page.locator('.message.assistant').last
    expect(page.locator('#starts button')).to_have_count(7)
    capture('empty')

    # A written answer: the plan arrives before the first word and the keys repeat it in yellow.
    enter('Why is the sky blue?')
    expect(last().locator('details.plan')).to_be_visible(timeout=long_wait)
    if not real:
        expect(page.locator('.body.live')).to_be_visible()
        capture('streaming')
    wait()
    expect(last().locator('.body')).not_to_be_empty()
    expect(page.locator('#snapshot-status')).to_have_text('State saved on this device')
    assert page.evaluate("modelEvents.some(e => e.type === 'plan' && e.decision && Array.isArray(e.pick))")
    expect(page.locator('#keys-format [data-state=model]')).to_have_count(1)
    last().locator('details.plan summary').click()
    # The reading opens in the reply's margin at every width.
    expect(last().locator('.bars li.top').first).to_be_visible()
    capture('answer')
    if real:
        # The trained model decides: print what each request became, without assuming the outcome.
        for name, text in REAL_PROBES:
            enter(text)
            wait()
            note = last().locator('details.plan summary b')
            made = last().evaluate("el => el.querySelector('.slot [class*=made-]')?.className.split(' ')[0] || ''")
            body = ' '.join(last().locator('.body').inner_text().split())[:90]
            print(f"real {prefix} {name}: {note.inner_text() if note.count() else 'no plan'} | {made or 'text'} | {body}", flush=True)
            capture('real-' + name)
            if PROBE_ONLY:
                last().locator('details.plan summary').click()
                print('   ', ' '.join(last().locator('details.plan').inner_text().split())[:700], flush=True)
        if PROBE_ONLY:
            return
        page.locator('#inside-tab, .rail [data-view=inside]').first.click()
    else:
        # Lock a shape: the next reply takes it and the note says who chose it.
        page.locator('#keys-format [data-value=steps]').click()
        expect(page.locator('#keys-format [data-state=locked]')).to_have_count(1)
        enter('Tell me about coffee.')
        wait()
        expect(last().locator('.body ol li')).to_have_count(3)
        expect(last().locator('.how .turned')).to_have_text('steps')
        capture('locked-steps')
        page.locator('#keys-format [data-value=steps]').click()
        expect(page.locator('#keys-format [data-state=locked]')).to_have_count(0)
        for text, check in [('Name three cities as a list.', '.body ul li'), ('Write code for a function that adds.', '.body pre'),
                            ('18 × 24 + 7', '.figure'), ('Bar chart: tea 12, coffee 30, juice 7', '.slot .made-chart'),
                            ('Design a poster for a jazz night', '.slot .made-design'), ('5 km to miles', '.slot .made-convert'),
                            ('Set a timer for 3 minutes', '.slot .made-timer')]:
            enter(text)
            wait()
            expect(last().locator(check).first).to_be_visible()
            page.locator('#stream').evaluate('el => el.scrollTop = el.scrollHeight')
            capture('made-' + text.split()[0].lower().strip(':'))
        assert page.locator('.message.assistant .figure').first.inner_text().strip() == '439'
        enter('My name is İpek. Remind me of the name.')
        wait()
        last().locator('.echo-pointer').first.click()
        expect(page.locator('#turn-0')).to_be_focused()
        capture('echo')
        page.reload()
        expect(page.locator('.message.assistant')).to_have_count(10)
        expect(page.locator('.message .slot').first).to_be_visible()
        capture('reloaded')
        page.locator('#find').click()
        page.locator('#query').fill('coffee')
        expect(page.locator('#matches button').first).to_be_visible()
        capture('find')
        page.locator('#search [data-close]').click()  # Escape would only clear the search field first
        page.locator('#controls').click()
        capture('controls')
        page.locator('#temp').fill('1.5')
        page.get_by_role('button', name='Save controls').click()
        expect(page.locator('#prefs')).not_to_be_visible()  # the save is asynchronous; a person cannot type under the open dialog
        enter('Try once more.')
        wait()
        expect(page.locator('#status')).to_have_text('The local runtime could not finish.')
        capture('error')
        page.locator('#menu').click()
        expect(page.locator('#sessions')).to_be_visible()
        capture('sessions')
        page.locator('#closemenu').click()
        page.locator('#actions').click()
        capture('actions')
        page.locator('#deletechat').click()
        expect(page.locator('#confirmdelete')).to_be_visible()
        capture('delete')
        page.keyboard.press('Escape')
        if page.locator('#manage').is_visible():
            page.keyboard.press('Escape')
        page.locator('.rail [data-view=inside]').click()
    expect(page.locator('#inside')).to_be_visible()
    capture('inside')
    page.locator('#readText').fill('Bar chart: tea 12, coffee 30, juice 7')
    page.locator('#run-read').click()
    expect(page.locator('#readout')).to_be_visible(timeout=long_wait)
    expect(page.locator('#read-plan .bars li.top').first).to_be_visible()
    page.locator('#read-form').scroll_into_view_if_needed()
    capture('inside-read')
    page.locator('#run-trace').scroll_into_view_if_needed()
    page.locator('#run-trace').click()
    expect(page.locator('#trace-result')).to_be_visible(timeout=long_wait)
    assert page.locator('#echo-arcs .trace-arc').count()
    page.locator('#echo-arcs').scroll_into_view_if_needed()
    capture('inside-trace')
    capture('inside-full', full=True)
    page.locator('.rail [data-view=get]').click()
    expect(page.locator('#weightfiles > *')).to_have_count(2)
    capture('get')
    assert not errors, errors

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path, nargs='?', default=Path('/tmp/franok-browser'))
    parser.add_argument('--url')
    parser.add_argument('--real', action='store_true')
    parser.add_argument('--probes', help='real model only: messages separated by |; prints each plan and stops')
    parser.add_argument('--fixture', type=Path, default=Path('/tmp/franok-bench-07'))
    parser.add_argument('--width', type=int, choices=(360, 1440))
    parser.add_argument('--theme', choices=('light', 'dark'))
    args = parser.parse_args()
    if args.probes:
        REAL_PROBES, PROBE_ONLY = [(f'probe-{i}', text) for i, text in enumerate(args.probes.split('|'))], True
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
                    context = browser.new_context(viewport=dict(width=width, height=height),
                                                  reduced_motion='reduce' if width == 360 else 'no-preference',
                                                  is_mobile=width == 360, has_touch=width == 360,
                                                  user_agent=('Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 Chrome/120.0.0.0 Mobile Safari/537.36'
                                                              if width == 360 else None))
                    if not args.real:
                        install_mock(context)
                    verify(context.new_page(), url, args.output, f'{width}-{theme}', args.real, theme)
                    print(f'{width}×{height} {theme}: passed', flush=True)
                    context.close()
            browser.close()
    finally:
        if server:
            server.shutdown()
            server.server_close()
