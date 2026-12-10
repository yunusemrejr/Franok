"""Follow every local reference from a web bundle's index.html and fail on a missing file or a retired reference.

Usage: check_bundle.py DIR [staged|source]. The staged mode also scans text files for retired asset names.
"""
import re, sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(sys.argv[1]).resolve(strict=True)
staged = len(sys.argv) < 3 or sys.argv[2] == 'staged'
SCRIPT = [
    re.compile(r"""\b(?:import|export)\s+(?:[^'";]*?\s+from\s+)?["']([^"']+)["']"""),
    re.compile(r"""\bimport\s*\(\s*["']([^"']+)["']\s*\)"""),
    re.compile(r"""\bnew\s+URL\(\s*["']([^"']+)["']\s*,\s*import\.meta\.url"""),
    re.compile(r"""\bnew\s+(?:Shared)?Worker\(\s*["']([^"']+)["']"""),
]
CSS = [re.compile(r"""url\(\s*["']?([^"')]+?)["']?\s*\)"""), re.compile(r"""@import\s+["']([^"']+)["']""")]

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.found = []
    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ('src', 'href') and value:
                self.found.append(value)
            elif key == 'style' and value:
                self.found += [m for rx in CSS for m in rx.findall(value)]

def references(path):
    if path.suffix not in ('.html', '.htm', '.mjs', '.js', '.css'):
        return []
    try:
        text = path.read_text(encoding='utf-8')
    except UnicodeDecodeError:
        raise SystemExit(f'Not UTF-8 text: {path}')
    if path.suffix in ('.html', '.htm'):
        parser = Links()
        parser.feed(text)
        return parser.found
    if path.suffix in ('.mjs', '.js'):
        return [m for rx in SCRIPT for m in rx.findall(text)]
    return [m for rx in CSS for m in rx.findall(text)]

reached, missing, queue = set(), [], [root / 'index.html']
while queue:
    path = queue.pop()
    if path in reached:
        continue
    reached.add(path)
    for ref in references(path):
        url = urlsplit(ref)
        if url.scheme or url.netloc or not url.path:
            continue
        base = root if url.path.startswith('/') else path.parent
        target = (base / unquote(url.path).lstrip('/')).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            missing.append(f'{path.relative_to(root)} -> {ref}')
        else:
            queue.append(target)
if missing:
    raise SystemExit('Missing or unsafe local references:\n  ' + '\n  '.join(sorted(set(missing))))
if staged:
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.suffix in ('.html', '.mjs', '.js', '.css', '.json', '.svg', '.txt'):
            data = path.read_bytes()
            for banned in (b'cup.svg', b'search-worker', b'recall.bin'):
                if banned in data:
                    raise SystemExit(f'Retired reference {banned.decode()} in {path.relative_to(root)}')
print(f'Bundle references OK: {root} ({len(reached)} files reached from index.html, 0 missing)')
