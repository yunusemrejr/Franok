"""Ubuntu smoke test with an isolated profile; seeded runs need no remote weights."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from playwright.sync_api import expect, sync_playwright

VERSION = json.loads((Path(__file__).resolve().parents[1] / 'package.json').read_text())['version']
EDGE_ID = 'franok-1-255m'
EDGE_RELEASE = next(model for model in json.loads(
    (Path(__file__).resolve().parents[1] / 'web/release.json').read_text(),
)['edgeModels'] if model['id'] == EDGE_ID)['gguf']


@contextmanager
def launch(pw, launcher, profile, output, offline):
    portfile = profile / 'DevToolsActivePort'
    portfile.unlink(missing_ok=True)
    log_path = output / 'launcher.log'
    with log_path.open('ab') as log:
        proc = subprocess.Popen(
            [launcher, f'--user-data-dir={profile}', '--remote-debugging-port=0',
             '--disable-background-networking',
             *(['--no-proxy-server', '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost']
               if offline else [])],
            stdout=log, stderr=log,
        )
    try:
        for _ in range(120):
            if portfile.is_file():
                break
            if proc.poll() is not None:
                raise RuntimeError(f'Launcher exited; see {log_path}')
            time.sleep(0.15)
        else:
            raise RuntimeError(f'No DevTools port; see {log_path}')
        port, endpoint = portfile.read_text().splitlines()[:2]
        browser = pw.chromium.connect_over_cdp(f'ws://127.0.0.1:{port}{endpoint}', timeout=15000)
        context = browser.contexts[0]
        page = context.pages[0] if context.pages else context.wait_for_event('page')
        page.wait_for_url('franok://app/index.html*')
        yield page
        page.close()
        proc.wait(timeout=15)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def generate(page, prompt):
    page.locator('#draft').fill(prompt)
    page.locator('#send').click()
    expect(page.locator('#snapshot-status')).to_have_text('State cached', timeout=180000)
    messages = page.locator('.message.assistant .body')
    return messages.last.inner_text() if messages.count() else ''


def generate_edge(page, prompt):
    page.locator('#draft').fill(prompt)
    with page.expect_response(lambda response: response.url.endswith('/api/franok1/stream')) as stream:
        page.locator('#send').click()
    assert stream.value.ok, stream.value.status
    expect(page.locator('#send')).to_be_enabled(timeout=45000)
    expect(page.locator('#status')).not_to_contain_text('failed', ignore_case=True)
    answer = page.locator('.message.assistant .body').last
    expect(answer).to_have_text(re.compile(r'\S'))
    expect(answer).not_to_have_text(re.compile(r'Loading model|<\|(?:user|assistant|end)\|>'))
    return answer.inner_text()


def smoke_edge(pw, launcher, profile, output):
    prompt = 'Write a short opening about a bicycle ride.'
    with launch(pw, launcher, profile, output, offline=True) as page:
        expect(page.locator('#model-select')).to_have_value(EDGE_ID)
        status = page.evaluate("fetch('./api/franok1/status').then(response => response.json())")
        assert status['available'], status
        answer = generate_edge(page, prompt)
        page.screenshot(path=output / 'desktop.png', timeout=20000, animations='disabled')
    with launch(pw, launcher, profile, output, offline=True) as page:
        expect(page.locator('#model-select')).to_have_value(EDGE_ID)
        expect(page.locator('.message.user .body').first).to_have_text(prompt)
        expect(page.locator('.message.assistant .body').first).to_have_text(answer, use_inner_text=True)
        generate_edge(page, 'Now write a rhyme about a sailing boat.')
    return dict(version=VERSION, model=EDGE_ID, backend=status['backend'], restarted=True, offline=True,
                saved_transcript=True, answer_had_text=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--seed-cache', type=Path)
    p.add_argument('--launcher', type=Path, default=Path.home() / '.local/bin/franok')
    p.add_argument('--franok1', action='store_true', help='Test the native GGUF path offline')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='franok-desktop-test-') as temp, sync_playwright() as pw:
        profile = Path(temp)
        if args.seed_cache:
            with args.seed_cache.open('rb') as f:
                digest = hashlib.file_digest(f, 'sha256').hexdigest()
            cache = profile / 'weights'
            cache.mkdir()
            if args.franok1:
                if digest != EDGE_RELEASE['sha256']:
                    p.error('--seed-cache must match the Franok-1 release GGUF SHA-256')
                shutil.copyfile(args.seed_cache, cache / EDGE_RELEASE['file'])
            else:
                ext = args.seed_cache.suffix.lstrip('.') or 'q4'
                shutil.copyfile(args.seed_cache, cache / f'{digest}.{ext}')

        if args.franok1:
            report = smoke_edge(pw, args.launcher, profile, args.output)
            (args.output / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n')
            print(report)
            return

        prompt = 'Write a short description of a bicycle near Ankara.'
        with launch(pw, args.launcher, profile, args.output, offline=bool(args.seed_cache)) as page:
            page.locator('#model-select').select_option('v2')
            expect(page.locator('#model-select')).to_have_value('v2')
            expect(page.locator('#model-select option[value="v2-logic"]')).to_contain_text('Franok 2 Logic')
            expect(page.locator('[aria-label="Weight precision"] button[aria-pressed="true"]')).to_contain_text('Q4')
            expect(page.locator('[aria-label="Weight precision"]')).to_contain_text('Q8')
            expect(page.locator('[aria-label="Weight precision"]')).to_contain_text('F16')
            answer = generate(page, prompt)
            page.bring_to_front()
            page.screenshot(path=args.output / 'desktop.png', timeout=20000, animations='disabled')

        with launch(pw, args.launcher, profile, args.output, offline=True) as page:
            expect(page.locator('.message.user .body').first).to_have_text(prompt)
            if answer:
                expect(page.locator('.message.assistant .body').first).to_have_text(answer, use_inner_text=True)
            page.locator('#find').click()
            page.locator('#query').fill('Ankara')
            page.locator('#matches button').filter(has_text='Ankara').first.click()
            expect(page.locator('#search')).not_to_be_visible()
            page.locator('[data-view=inside]:visible').first.click()
            page.locator('#run-trace').click()
            expect(page.locator('#trace-result')).to_be_visible(timeout=180000)
            page.locator('#predictPiece').click()
            expect(page.locator('#pieceOdds li').first).to_be_visible(timeout=180000)
            page.locator('[data-view=chat]:visible').first.click()
            generate(page, 'Bana bir bisiklet yolculuğunun nasıl başladığını anlat.')

    report = dict(version=VERSION, precision='q4', restarted=True, offline=True,
                  saved_transcript=True, saved_model_state=True, word_search=True,
                  trace_and_predict=True, answer_had_text=bool(answer))
    (args.output / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report)


if __name__ == '__main__':
    main()
