#!/usr/bin/env bash
# Prepare the Franok 2.0.0 dual-model release without changing the checkout; publishing is an explicit opt-in.
set -euo pipefail
caller=$PWD
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd -- "$root"
version=2.0.0
tag=v$version
py=$root/.venv/bin/python
notes=$root/docs/releases/2.0.0.md
stages=(preflight export hf stage deb installer site source github local)
mode='dry-run'
export_v2='' export_logic='' run_v2='' run_logic=''
role_v2='General English & Turkish'
role_logic='Logic, maths & CS'
staging='' revision='' speed='' device='' summary='' eval_url='' hold='0.45'
selected=()

usage() {
  cat <<EOF
Usage: bash $0 [--dry-run | --publish] [options] [STAGE...]
  --export-v2 DIR     Existing franok-echo-v4 export directory for Franok 2 (v2).
  --export-logic DIR  Existing franok-echo-v4 export directory for Franok 2 Logic (v2-logic).
  --run-v2 DIR        Checkpoint directory (config.json, model.safetensors) to export v2 via training.v2.export.
  --run-logic DIR     Checkpoint directory (config.json, model.safetensors) to export v2-logic via training.v2.export.
  --role-v2 STR       Role label for v2 (default: 'General English & Turkish').
  --role-logic STR    Role label for v2-logic (default: 'Logic, maths & CS').
  --staging DIR       Reuse an earlier staging directory (/tmp/franok-2.0.0-*). Default: a new /tmp directory.
  --revision SHA      40-hex HuggingFace commit SHA (auto-captured from hf stage when publishing).
  --tokens-per-second N --device TEXT
  --evaluation-summary TEXT --evaluation-url HTTPS_URL --hold NUMBER (default: 0.45)
  --check-web DIR     Verify local web bundle references from index.html and exit.

Stages (default order):
  preflight  Check branch, tools, inputs, and deploy/post-receive 2.0.0 readiness.
  export     Copy or export Q4, Q8 and F16 weights + tokenizer.json for both v2 and v2-logic.
  hf         Validate and upload both models under releases/$tag/{v2,v2-logic} on HF (dry-run never touches HF).
  stage      Stage web/, v2/ & v2-logic/ manifests/tokenizers, emit release.json, verify schema & desktop/package.py.
  deb        Build and seal franok_${version}_amd64.deb; verify extracted package against staged web.
  installer  Mirror franok_${version}_amd64.deb on HF; have Namecheap fetch and verify SHA-256.
  site       Check committed web tree and deploy/post-receive v2 awareness, push and verify.
  source     Mirror the committed Git tree under releases/$tag/source on HF.
  github     Tag $tag from $notes and push.
  local      Install the source launcher and smoke-test it with an isolated profile.

Dry-run is the default and never uploads, tags, pushes, deploys, or modifies tracked repo files.
Note: deploy/post-receive currently validates 0.8 flat manifests (model-f32.json); update it to check
web/v2/ and web/v2-logic/ manifests before running --publish site.
EOF
}

die() { printf '%s\n' "$*" >&2; exit 1; }
# Paths given on the command line are relative to the directory the script was started from.
from_caller() { case $1 in /*) realpath -m -- "$1" ;; *) realpath -m -- "$caller/$1" ;; esac; }
existing_dir() { local path; path=$(from_caller "$1"); [[ -d $path ]] || die "Not a directory: $path"; printf '%s\n' "$path"; }
print_cmd() { printf 'DRY RUN:'; printf ' %q' "$@"; printf '\n'; }
outward() { if [[ $mode == dry-run ]]; then print_cmd "$@"; else "$@"; fi; }
stage_selected() { [[ " ${selected[*]} " == *" $1 "* ]]; }

# Follows every local reference from index.html, through scripts, workers and style sheets, and fails on a missing file.
check_bundle() {
  "$py" - "$1" "${2:-staged}" <<'PY'
import re, sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(sys.argv[1]).resolve(strict=True)
staged = sys.argv[2] == 'staged'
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
PY
}

# Validates staged release.json schema, SHA-256 & <100MB weight invariants, and desktop/package.py compatibility.
verify_staged_v2() {
  "$py" - "$1" "$2" "$3" "$version" <<'PY'
import hashlib, json, re, sys
from pathlib import Path

web = Path(sys.argv[1]).resolve(strict=True)
w_v2 = Path(sys.argv[2]).resolve(strict=True)
w_logic = Path(sys.argv[3]).resolve(strict=True)
version = sys.argv[4]

def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

release = json.loads((web / 'release.json').read_text(encoding='utf-8'))
assert release['version'] == version, f"version {release['version']!r} != {version!r}"
assert re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', release['version']), 'desktop/package.py version regex failed'
assert release['defaultModel'] == 'v2', 'defaultModel must be v2'
assert release['default'] == 'q4', 'default format must be q4'
assert re.fullmatch(r'[0-9a-f]{40}', release['revision']), 'revision must be 40-char hex'
assert release['architectureWindow'] == 1024, 'architectureWindow must be 1024'
assert isinstance(release['parameters'], int) and release['parameters'] > 0, 'invalid parameters'
assert isinstance(release['plan']['hold'], (int, float)) and 0 <= release['plan']['hold'] <= 1, 'invalid plan.hold'
assert release['installer']['file'] == f'franok_{version}_amd64.deb', 'wrong installer filename'
assert release['installer']['version'] == version, 'wrong installer version'

models = release['models']
assert set(models.keys()) == {'v2', 'v2-logic'}, f'unexpected models keys: {list(models.keys())}'
for model_id, weight_dir in (('v2', w_v2), ('v2-logic', w_logic)):
    spec = models[model_id]
    assert isinstance(spec['name'], str) and spec['name'], f'{model_id}: missing name'
    assert isinstance(spec['role'], str) and spec['role'], f'{model_id}: missing role'
    assert spec['default'] == 'q4', f'{model_id}: default must be q4'
    tok_target = (web / spec['tokenizer']).resolve()
    assert tok_target.is_relative_to(web) and tok_target.is_file(), f'{model_id}: missing tokenizer {spec["tokenizer"]}'
    assert set(spec['formats'].keys()) == {'q4', 'q8', 'f16'}, f'{model_id}: wrong formats'
    for fmt, asset in spec['formats'].items():
        # Exact desktop/package.py manifest path containment and file check
        m_target = (web / asset['manifest']).resolve()
        assert m_target.is_relative_to(web) and m_target.is_file(), f'{model_id}/{fmt}: missing manifest {asset["manifest"]}'
        manifest = json.loads(m_target.read_text(encoding='utf-8'))
        assert manifest['format'] == 'franok-echo-v4', f'{model_id}/{fmt}: wrong manifest format'
        blob = weight_dir / f'model.{fmt}'
        actual_bytes = blob.stat().st_size
        assert actual_bytes < 100_000_000, f'{model_id}/{fmt}: exceeds 100MB limit ({actual_bytes})'
        assert actual_bytes == manifest['bytes'] == asset['bytes'], f'{model_id}/{fmt}: byte count mismatch'
        actual_sha = sha256(blob)
        assert actual_sha == manifest['sha256'] == asset['sha256'], f'{model_id}/{fmt}: SHA-256 mismatch'
        expected_url = f"https://huggingface.co/yunusemrejr/Franok/resolve/{release['revision']}/releases/v{version}/{model_id}/model.{fmt}"
        assert asset['url'] == expected_url, f'{model_id}/{fmt}: unexpected url {asset["url"]}'

assert release['formats'] == models['v2']['formats'], 'top-level formats must alias models.v2.formats'
assert (web / 'tokenizer.json').is_file(), 'missing legacy fallback web/tokenizer.json'
assert not (web / 'model-f32.json').exists(), 'stale 0.8 model-f32.json leaked into staged web/'
assert not (web / 'installer.json').exists(), 'stale installer.json leaked into staged web/'
print(f"Staged v2 release OK: {web} (v2 + v2-logic schema, <100MB, SHA-256, desktop/package.py compatible)")
PY
}

check_post_receive_v2() {
  local hook=$root/deploy/post-receive active
  [[ -f $hook ]] || { printf 'NOTE: missing %s\n' "$hook"; return 1; }
  active=$(sed -E 's/[[:space:]]*#.*$//' "$hook" | grep -Ev '^[[:space:]]*$' || true)
  if grep -Eq '(^|[^[:alnum:]_-])v2/' <<<"$active" && grep -Eq '(^|[^[:alnum:]_-])v2-logic([^[:alnum:]_]|$)' <<<"$active"; then
    # Allow legacy 0.8 model-f32.json only inside a separate fallback elif branch, never required for 2.0.0.
    if grep -Eq 'model-f32\.json' <<<"$active" && ! grep -Eq '^[[:space:]]*elif\b' <<<"$active"; then
      printf 'NOTE: deploy/post-receive still hard-requires 0.8 model-f32.json alongside v2; isolate 0.8 checks in an elif fallback before --publish site.\n'
      return 1
    fi
    return 0
  fi
  if grep -Eq 'release\.json' <<<"$active" && grep -Eq '\b(python3?|jq|node|php)\b' <<<"$active" && ! grep -Eq '(^|[^!])model-f32\.json' <<<"$active"; then
    return 0
  fi
  printf 'NOTE: deploy/post-receive does not verify 2.0.0 model paths (v2/ and v2-logic) or release.json-driven manifests; update it before running --publish site.\n'
  return 1
}

pkg_version() {
  "$py" - "$root/package.json" <<'PY'
import json, sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))['version'])
PY
}

if [[ ${1:-} == --check-web ]]; then
  [[ $# == 2 ]] || die 'Usage: --check-web DIR'
  check_bundle "$(existing_dir "$2")" source
  exit
fi

while (($#)); do
  case $1 in
    --help|-h) usage; exit 0 ;;
    --dry-run) mode='dry-run'; shift ;;
    --publish) mode=publish; shift ;;
    --export-v2|--export-logic|--run-v2|--run-logic|--role-v2|--role-logic|--staging|--revision|--tokens-per-second|--device|--evaluation-summary|--evaluation-url|--hold)
      (($# >= 2)) && [[ -n $2 ]] || die "Missing value for $1"
      case $1 in
        --export-v2) export_v2=$(existing_dir "$2") ;;
        --export-logic) export_logic=$(existing_dir "$2") ;;
        --run-v2) run_v2=$(existing_dir "$2") ;;
        --run-logic) run_logic=$(existing_dir "$2") ;;
        --role-v2) role_v2=$2 ;;
        --role-logic) role_logic=$2 ;;
        --staging) staging=$(existing_dir "$2") ;;
        --revision) revision=$2 ;;
        --tokens-per-second) speed=$2 ;;
        --device) device=$2 ;;
        --evaluation-summary) summary=$2 ;;
        --evaluation-url) eval_url=$2 ;;
        --hold) hold=$2 ;;
      esac
      shift 2 ;;
    preflight|export|hf|stage|deb|installer|site|source|github|local) selected+=("$1"); shift ;;
    *) die "Unknown option or stage: $1 (see --help)" ;;
  esac
done
((${#selected[@]})) || selected=("${stages[@]}")

if [[ -z $staging ]]; then
  staging=$(mktemp -d /tmp/franok-2.0.0-XXXXXXXX)
  printf '%s\n' "$mode" > "$staging/mode"
else
  [[ -O $staging && $staging == /tmp/franok-2.0.0-* && -f $staging/mode ]] || die 'Not a Franok 2.0.0 release staging directory.'
  [[ $(<"$staging/mode") == "$mode" ]] || die 'Do not reuse a dry-run staging directory for publication.'
fi
if [[ -z $revision && -s $staging/revision ]]; then
  revision=$(<"$staging/revision")
fi

save_revision() {
  local rev=$1 tmp
  tmp=$(mktemp "$staging/.revision-XXXXXXXX")
  printf '%s\n' "$rev" > "$tmp"
  mv -f -- "$tmp" "$staging/revision"
}

web=$staging/web
weights_v2=$staging/weights/v2
weights_logic=$staging/weights/v2-logic
deb=$staging/franok_${version}_amd64.deb
hf=(env HF_HUB_DISABLE_PROGRESS_BARS=1 "$py" -m tools.release_v2_hf)
dry=()
if [[ $mode == dry-run ]]; then dry=(--dry-run); fi

active_v2_dir() {
  if [[ -d $weights_v2 ]]; then printf '%s\n' "$weights_v2"
  elif [[ -n $export_v2 ]]; then printf '%s\n' "$export_v2"
  else die 'Missing staged v2 weights; run export or pass --export-v2.'
  fi
}

active_logic_dir() {
  if [[ -d $weights_logic ]]; then printf '%s\n' "$weights_logic"
  elif [[ -n $export_logic ]]; then printf '%s\n' "$export_logic"
  else die 'Missing staged v2-logic weights; run export or pass --export-logic.'
  fi
}

printf '%s: %s\n' "$mode" "$staging"
for given in "export-v2:$export_v2" "export-logic:$export_logic" "run-v2:$run_v2" "run-logic:$run_logic"; do
  [[ ${given#*:} ]] && printf '  %s\n' "${given/:/ }"
done

# Runs before every outward stage, including resumed runs. Requires clean main + version == 2.0.0 before any real publish.
guard_outward() {
  local stage_name=$1
  printf 'Guard (%s): main branch, clean tree, version == %s%s\n' \
    "$stage_name" "$version" "$([[ $stage_name == hf ]] || printf ', staged web equals web/')"
  [[ $(git branch --show-current) == main ]] || die "Stage $stage_name publishes: switch to main first."
  if [[ $mode == publish ]]; then
    [[ -z $(git status --porcelain) ]] || die "Stage $stage_name publishes: commit or clean working tree on main first."
    local pv
    pv=$(pkg_version)
    [[ $pv == "$version" ]] || die "Stage $stage_name publishes: package.json version is $pv, expected $version."
    if [[ $stage_name != hf ]]; then
      [[ -d $web ]] || die "Stage $stage_name publishes: missing staged web directory $web."
      diff -qr -- "$web" "$root/web" || die 'Commit the exact staged web tree before publishing.'
      local rv
      rv=$("$py" -c "import json,sys; print(json.load(open(sys.argv[1]))['version'])" "$root/web/release.json")
      [[ $rv == "$version" ]] || die "web/release.json version is $rv, expected $version."
    fi
  fi
}

st_preflight() {
  [[ $(git branch --show-current) == main ]] || die 'Switch to main first.'
  [[ -x $py ]] || die 'Missing the repository Python environment.'
  local cmd
  for cmd in node dpkg-deb desktop-file-validate sha256sum curl; do
    command -v "$cmd" >/dev/null || die "Missing $cmd"
  done
  if stage_selected deb || stage_selected local; then
    [[ -x $root/node_modules/electron/dist/electron ]] || die 'The pinned Electron distribution is not installed.'
  fi
  if stage_selected export; then
    [[ -d $export_v2 || -d $run_v2 ]] || die 'Pass --export-v2 or --run-v2.'
    [[ -d $export_logic || -d $run_logic ]] || die 'Pass --export-logic or --run-logic.'
  fi
  if stage_selected stage; then
    if [[ $mode == publish ]]; then
      [[ -n $speed && -n $device && -n $summary && -n $eval_url && -n $hold ]] ||
        die 'Pass --tokens-per-second, --device, --evaluation-summary, --evaluation-url, and --hold for publish.'
    else
      if [[ -z $speed ]]; then speed='1.0'; fi
      if [[ -z $device ]]; then device='dry-run'; fi
      if [[ -z $summary ]]; then summary='dry-run validation'; fi
      if [[ -z $eval_url ]]; then eval_url="https://github.com/yunusemrejr/Franok/blob/$tag/docs/releases/$version.md"; fi
    fi
  fi
  if stage_selected github && [[ ! -s $notes ]]; then
    [[ $mode == dry-run ]] || die "Missing release notes: $notes"
    printf 'Release notes required before tagging: %s\n' "$notes"
  fi
  check_post_receive_v2 || true
}

export_one() {
  local label=$1 src_export=$2 src_run=$3 dest=$4
  mkdir -p -- "$dest"
  local fmt manifest blob checkpoint
  for fmt in q4 q8 f16; do
    manifest=model-$fmt.json
    blob=model.$fmt
    if [[ -n $src_export && -s $src_export/$manifest && -s $src_export/$blob ]]; then
      cp --reflink=auto -- "$src_export/$manifest" "$src_export/$blob" "$dest/"
    else
      checkpoint=${src_run:-${src_export:+$src_export/run}}
      [[ -n $checkpoint && -s $checkpoint/config.json && -s $checkpoint/model.safetensors ]] ||
        die "Missing $label $fmt export and checkpoint; pass --run-${label#v2-} or --export-${label#v2-}."
      env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 "$py" -m training.v2.export \
        --run "$checkpoint" --out "$dest" --weights "$fmt"
    fi
  done
  if [[ -n $src_export && -s $src_export/tokenizer.json ]]; then
    cp -f --reflink=auto -- "$src_export/tokenizer.json" "$dest/tokenizer.json"
  elif [[ -n $src_run && -s $src_run/tokenizer.json ]]; then
    cp -f --reflink=auto -- "$src_run/tokenizer.json" "$dest/tokenizer.json"
  elif [[ ! -s $dest/tokenizer.json ]]; then
    die "Missing $label tokenizer.json."
  fi
  printf 'Exported %s -> %s\n' "$label" "$dest"
}

st_export() {
  export_one v2 "$export_v2" "$run_v2" "$weights_v2"
  export_one v2-logic "$export_logic" "$run_logic" "$weights_logic"
}

st_hf() {
  guard_outward hf
  local v2_dir logic_dir
  v2_dir=$(active_v2_dir)
  logic_dir=$(active_logic_dir)
  if [[ $mode == dry-run ]]; then
    "${hf[@]}" weights-v2 --dry-run --export-v2 "$v2_dir" --export-logic "$logic_dir"
    if [[ -z $revision ]]; then printf -v revision '%040d' 0; fi
    [[ $revision =~ ^[0-9a-f]{40}$ ]] || die "Invalid --revision: $revision"
    save_revision "$revision"
    printf 'HF weights revision (dry-run): %s\n' "$revision"
  else
    revision=$("${hf[@]}" weights-v2 --export-v2 "$v2_dir" --export-logic "$logic_dir")
    [[ $revision =~ ^[0-9a-f]{40}$ ]] || die "Unexpected HF commit SHA from weights-v2: $revision"
    save_revision "$revision"
    printf 'HF weights revision: %s\n' "$revision"
  fi
}

st_stage() {
  local v2_dir logic_dir
  v2_dir=$(active_v2_dir)
  logic_dir=$(active_logic_dir)
  if [[ -z $revision && -s $staging/revision ]]; then
    revision=$(<"$staging/revision")
  fi
  if [[ $mode == dry-run && -z $revision ]]; then printf -v revision '%040d' 0; fi
  [[ $revision =~ ^[0-9a-f]{40}$ ]] || die 'Pass --revision with an HF commit SHA or run hf first.'
  [[ $mode == dry-run || $revision != 0000000000000000000000000000000000000000 ]] || die 'Refusing a fixture revision.'
  "$py" -m tools.release_v2_hf stage-v2 \
    --export-v2 "$v2_dir" \
    --export-logic "$logic_dir" \
    --staging "$staging" \
    --revision "$revision" \
    --role-v2 "$role_v2" \
    --role-logic "$role_logic" \
    --tokens-per-second "$speed" \
    --device "$device" \
    --evaluation-summary "$summary" \
    --evaluation-url "$eval_url" \
    --hold "$hold"
  check_bundle "$web"
  verify_staged_v2 "$web" "$v2_dir" "$logic_dir"
}

st_deb() {
  [[ -s $web/release.json ]] || die 'Run stage first.'
  if [[ ! -s $deb ]]; then
    "$py" desktop/package.py --web "$web" --out "$staging"
  fi
  "$py" -m tools.release_v2_hf seal-v2 "$web" "$deb"
  [[ $(dpkg-deb -f "$deb" Version) == "$version" && $(dpkg-deb -f "$deb" Architecture) == amd64 ]] ||
    die 'Wrong package metadata.'
  local qa app
  qa=$(mktemp -d "$staging/desktop-XXXXXXXX")
  printf 'Desktop QA: %s\n' "$qa"
  dpkg-deb -x "$deb" "$qa/extracted"
  app=$qa/extracted/opt/franok
  diff -qr --exclude=release.json --exclude=installer.json "$web" "$app/resources/app/web"
  "$py" - "$web/release.json" "$app/resources/app/web/release.json" "$web/installer.json" "$deb" <<'PY'
import hashlib, json, sys
from pathlib import Path
expected = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
actual = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
receipt = json.loads(Path(sys.argv[3]).read_text(encoding='utf-8'))
deb = Path(sys.argv[4])
with deb.open('rb') as f:
    digest = hashlib.file_digest(f, 'sha256').hexdigest()
assert (receipt['file'], receipt['bytes'], receipt['sha256']) == (deb.name, deb.stat().st_size, digest), \
    'Installer receipt does not match built .deb'
for key in ('bytes', 'sha256'):
    assert expected['installer'].pop(key) == receipt[key], f'release.json installer.{key} mismatch'
if expected != actual:
    raise SystemExit('Embedded release metadata differs from the staged metadata')
print('Extracted .deb metadata and web assets match staged release')
PY
}

st_installer() {
  guard_outward installer
  local name hash size oid remote url command
  name=franok_${version}_amd64.deb
  if [[ $mode == dry-run && ! -s $deb ]]; then
    print_cmd "${hf[@]}" installer-v2 "$deb"
    printf 'DRY RUN: ssh namecheap-git <fetch & verify %s in franok.yunusemrevurgun.com/downloads>\n' "$name"
    return
  fi
  [[ -s $deb && -s $web/installer.json ]] || die 'Run deb stage first to build and seal the installer.'
  hash=$(sha256sum "$deb" | cut -d' ' -f1)
  size=$(stat -c %s "$deb")
  "$py" - "$web/installer.json" "$name" "$hash" "$size" <<'PY'
import json, sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
if (r['file'], r['sha256'], str(r['bytes'])) != tuple(sys.argv[2:]):
    raise SystemExit('Installer does not match the web receipt')
PY
  if [[ $mode == dry-run ]]; then
    "${hf[@]}" installer-v2 --dry-run "$deb"
    oid='<HF installer upload commit SHA>'
  else
    oid=$("${hf[@]}" installer-v2 "$deb")
    [[ $oid =~ ^[0-9a-f]{40}$ ]] || die 'HF installer upload returned no commit SHA.'
  fi
  remote='franok.yunusemrevurgun.com/downloads'
  url="https://huggingface.co/yunusemrejr/Franok/resolve/$oid/desktop/$name"
  command="set -eu
mkdir -p '$remote'
cd '$remote'
if ! printf '%s  %s\n' '$hash' '$name' | sha256sum -c - >/dev/null 2>&1; then
  pending=\$(mktemp '.$name.XXXXXXXX.part')
  trap 'rm -f -- \"\$pending\"' EXIT
  curl --fail --location --silent --show-error --retry 3 --connect-timeout 20 --max-time 900 --output \"\$pending\" '$url'
  printf '%s  %s\n' '$hash' \"\$pending\" | sha256sum -c -
  chmod 644 \"\$pending\"
  mv -- \"\$pending\" '$name'
fi
printf '%s  %s\n' '$hash' '$name' > '$name.sha256'"
  if [[ $mode == dry-run ]]; then
    printf 'DRY RUN: ssh namecheap-git %q\n' "$command"
  else
    # shellcheck disable=SC2029
    ssh namecheap-git "$command"
  fi
}

st_site() {
  guard_outward site
  if ! check_post_receive_v2; then
    [[ $mode == dry-run ]] || die 'Update deploy/post-receive for web/v2/ and web/v2-logic/ manifests before publishing site.'
  fi
  bash deploy/publish.sh "${dry[@]}" --update-hook
}

st_source() {
  guard_outward source
  if [[ $mode == dry-run ]]; then
    "${hf[@]}" source-v2 --dry-run
  else
    "${hf[@]}" source-v2
  fi
}

st_github() {
  guard_outward github
  if [[ $mode == publish ]]; then
    [[ -s $notes ]] || die "Missing release notes: $notes"
    [[ $(git rev-parse HEAD) == "$(git rev-parse origin/main)" ]] || die 'Run site before github.'
  fi
  if [[ $mode == dry-run ]] || ! git show-ref --verify --quiet "refs/tags/$tag"; then
    outward git tag -a "$tag" -F "$notes"
  elif [[ $(git rev-parse "$tag^{commit}") != "$(git rev-parse HEAD)" || $(git cat-file -t "$tag") != tag ]]; then
    die "Existing $tag does not annotate HEAD."
  fi
  outward git push origin "$tag"
  if [[ $mode == dry-run ]]; then
    printf 'DRY RUN: tag %s triggers ubuntu-release.yml to publish verified release assets.\n' "$tag"
  fi
}

st_local() {
  guard_outward local
  local v2_dir
  v2_dir=$(active_v2_dir)
  outward bash "$root/desktop/install.sh"
  outward "$py" -m tests.desktop "$staging/local-app" --launcher "$HOME/.local/bin/franok" \
    --seed-cache "$v2_dir/model.q8"
}

if [[ ${selected[0]} != preflight ]]; then st_preflight; fi
for stage in "${selected[@]}"; do
  printf '\n== %s ==\n' "$stage"
  "st_$stage"
done
printf '\nCompleted %s in %s\n' "$mode" "$staging"
