#!/usr/bin/env bash
# Prepare the release without changing the checkout; publishing is an explicit opt-in.
set -euo pipefail
caller=$PWD
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd -- "$root"
version=0.8.0
tag=v$version
py=$root/.venv/bin/python
notes=$root/docs/releases/0.8.0.md
stages=(preflight export hf stage deb installer site source github local)
mode='dry-run'
input='' run='' staging='' revision='' speed='' device='' summary='' eval_url='' hold=''
selected=()

usage() {
  cat <<EOF
Usage: bash $0 [--dry-run | --publish] [options] [STAGE...]
  --export DIR   Take existing exports; when a precision is missing, use --run DIR
                 (or DIR/run) to export it into the staging directory.
  --run DIR      Export from config.json and model.safetensors.
  --staging DIR  Reuse an earlier staging directory. Default: a new /tmp directory.
  --revision SHA --tokens-per-second N --device TEXT
  --evaluation-summary TEXT --evaluation-url HTTPS_URL --hold NUMBER

Stages (default order):
  preflight  Check branch, tools and inputs; publishing requires a real release candidate.
  export     Copy or export Q4, Q8 and F32 into staging.
  hf         Upload model files under releases/$tag without changing older files or tags.
  stage      Fill a copy of web/release.json and copy the runtime and manifests.
  deb        Build and receipt the .deb; check the staged web and extracted app.
  installer  Mirror the .deb on HF; have Namecheap fetch it and verify SHA-256.
  site       Check the committed web tree, update the deploy hook, push and verify.
  source     Mirror the committed Git tree under releases/$tag/source on HF.
  github     Tag from $notes and push; the existing workflow publishes the verified .deb.
  local      Install the source launcher and smoke-test it with an isolated profile.

Dry-run is the default and never executes publishing, tagging or local installation.
For a later release, run --publish through 'deb', commit the staged web tree separately,
then resume with --publish --staging DIR installer site source github local.
EOF
}

die() { printf '%s\n' "$*" >&2; exit 1; }
# Paths given on the command line are relative to the directory the script was started from.
from_caller() { case $1 in /*) realpath -m -- "$1" ;; *) realpath -m -- "$caller/$1" ;; esac; }
existing_dir() { local path; path=$(from_caller "$1"); [[ -d $path ]] || die "Not a directory: $path"; printf '%s\n' "$path"; }
print_cmd() { printf 'DRY RUN:'; printf ' %q' "$@"; printf '\n'; }
outward() { if [[ $mode == dry-run ]]; then print_cmd "$@"; else "$@"; fi; }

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
    --export|--run|--staging|--revision|--tokens-per-second|--device|--evaluation-summary|--evaluation-url|--hold)
      (($# >= 2)) && [[ -n $2 ]] || die "Missing value for $1"
      case $1 in
        --export) input=$(existing_dir "$2") ;;
        --run) run=$(existing_dir "$2") ;;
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
  staging=$(mktemp -d /tmp/franok-0.8.0-XXXXXXXX)
  printf '%s\n' "$mode" > "$staging/mode"
else
  [[ -O $staging && $staging == /tmp/franok-0.8.0-* && -f $staging/mode ]] || die 'Not a release staging directory.'
  [[ $(<"$staging/mode") == "$mode" ]] || die 'Do not reuse a dry-run staging directory for publication.'
fi
web=$staging/web
weights=$staging/weights
deb=$staging/franok_${version}_amd64.deb
hf=(env HF_HUB_DISABLE_PROGRESS_BARS=1 "$py" -m tools.release_hf)
dry=()
if [[ $mode == dry-run ]]; then dry=(--dry-run); fi
printf '%s: %s\n' "$mode" "$staging"
for given in "export:$input" "run:$run"; do [[ ${given#*:} ]] && printf '  %s\n' "${given/:/ }"; done

st_preflight() {
  [[ $(git branch --show-current) == main ]] || die 'Switch to main first.'
  [[ -x $py ]] || die 'Missing the repository Python environment.'
  local cmd
  for cmd in node dpkg-deb desktop-file-validate; do command -v "$cmd" >/dev/null || die "Missing $cmd"; done
  [[ -x $root/node_modules/electron/dist/electron ]] || die 'The pinned Electron distribution is not installed.'
  if [[ " ${selected[*]} " == *' export '* ]]; then
    [[ -d $input || -d $run ]] || die 'Pass --export or --run.'
  fi
  if [[ " ${selected[*]} " == *' stage '* ]]; then
    [[ -n $speed && -n $device && -n $summary && -n $eval_url && -n $hold ]] || die 'Pass benchmark, evaluation metadata, and --hold.'
  fi
  if [[ " ${selected[*]} " == *' github '* && ! -s $notes ]]; then
    [[ $mode == dry-run ]] || die "Missing release notes: $notes"
    printf 'Release notes required before tagging: %s\n' "$notes"
  fi
}

st_export() {
  mkdir -p -- "$weights"
  local fmt manifest blob
  for fmt in q4 q8 f32; do
    manifest=model-$fmt.json; blob=model.$fmt
    if [[ -n $input && -s $input/$manifest && -s $input/$blob ]]; then
      cp --reflink=auto -- "$input/$manifest" "$input/$blob" "$weights/"
    else
      local checkpoint=${run:-${input:+$input/run}}
      [[ -n $checkpoint && -s $checkpoint/config.json && -s $checkpoint/model.safetensors ]] ||
        die "Missing $fmt export and checkpoint; pass --run."
      env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 "$py" -m training.sixth.export \
        --run "$checkpoint" --out "$weights" --weights "$fmt"
    fi
  done
}

st_hf() {
  guard_outward hf
  if [[ $mode == dry-run ]]; then
    print_cmd "${hf[@]}" weights-echo --export "$weights"
    print_cmd "$py" -c "from huggingface_hub import HfApi; HfApi().upload_file(repo_id='yunusemrejr/Franok', path_or_fileobj='docs/MODEL_CARD.md', path_in_repo='README.md', commit_message='Update model card for Franok $version')"
  else
    revision=$("${hf[@]}" weights-echo --export "$weights")
    "$py" -c "from huggingface_hub import HfApi; HfApi().upload_file(repo_id='yunusemrejr/Franok', path_or_fileobj='docs/MODEL_CARD.md', path_in_repo='README.md', commit_message='Update model card for Franok $version')"
  fi
}

st_stage() {
  if [[ $mode == dry-run && -z $revision ]]; then printf -v revision '%040d' 0; fi
  [[ $revision =~ ^[0-9a-f]{40}$ ]] || die 'Pass --revision with an HF commit SHA or run hf first.'
  [[ $mode == dry-run || $revision != 0000000000000000000000000000000000000000 ]] || die 'Refusing a fixture revision.'
  "$py" -m tools.release_hf stage-echo --export "$weights" --web "$web" --revision "$revision" \
    --tokens-per-second "$speed" --device "$device" --evaluation-summary "$summary" --evaluation-url "$eval_url" --hold "$hold"
  check_bundle "$web"
}

st_deb() {
  [[ -s $web/release.json ]] || die 'Run stage first.'
  if [[ ! -s $deb ]]; then
    "$py" desktop/package.py --web "$web" --out "$staging"
  fi
  "$py" -m tools.release_hf seal-echo "$web" "$deb"
  "$py" -m tests.check_release "$web" "$weights" --deb "$deb"
  node tests/check_release.mjs "$web" "$weights"
  [[ $(dpkg-deb -f "$deb" Version) == "$version" && $(dpkg-deb -f "$deb" Architecture) == amd64 ]] || die 'Wrong package metadata.'
  local qa app helper=/opt/google/chrome/chrome-sandbox
  qa=$(mktemp -d "$staging/desktop-XXXXXXXX")
  printf 'Desktop QA: %s\n' "$qa"
  dpkg-deb -x "$deb" "$qa/extracted"
  app=$qa/extracted/opt/franok
  diff -qr --exclude=release.json --exclude=installer.json "$web" "$app/resources/app/web"
  "$py" - "$web/release.json" "$app/resources/app/web/release.json" <<'PY'
import json, sys
from pathlib import Path
expected, actual = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
for key in ('bytes', 'sha256'):
    del expected['installer'][key]
if expected != actual:
    raise SystemExit('Embedded release metadata differs from the staged metadata')
PY
  [[ -x $helper && -u $helper && $(stat -Lc %u "$helper") == 0 ]] || die 'Missing the root-owned Chrome sandbox helper for the extracted package test.'
  ln -sfn -- "$helper" "$app/chrome-sandbox"
  printf '#!/usr/bin/env bash\nexport CHROME_DEVEL_SANDBOX=%q\nexec %q --class=franok "$@"\n' "$helper" "$app/franok" > "$qa/launch"
  chmod 755 "$qa/launch"
  "$py" -m tests.desktop "$qa/e2e" --launcher "$qa/launch" --seed-cache "$weights/model.q8"
}

st_installer() {
  guard_outward installer
  bash deploy/publish-installer.sh "${dry[@]}" "$deb" "$web/installer.json"
}

committed_candidate() {
  [[ $(git branch --show-current) == main && -z $(git status --porcelain) ]] || die 'Commit the release on main first.'
  diff -qr -- "$web" "$root/web" || die 'Commit the exact staged web tree before publishing.'
}

# Runs before every outward stage, including a resumed run that skips earlier stages. The hf stage uploads
# the weights before the staged web tree is committed, so it needs main only; later stages need the commit.
guard_outward() {
  printf 'Guard (%s): main branch%s\n' "$1" "$([[ $1 == hf ]] || printf ', clean tree, staged web equals web/')"
  [[ $(git branch --show-current) == main ]] || die "Stage $1 publishes: switch to main first."
  if [[ $1 != hf && $mode == publish ]]; then committed_candidate; fi
}

st_site() {
  guard_outward site
  bash deploy/publish.sh "${dry[@]}" --update-hook
}

st_source() {
  guard_outward source
  outward "${hf[@]}" source-echo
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
    printf 'DRY RUN: tag triggers ubuntu-release.yml: gh api reads tag/receipts; curl fetches origin or HF installer; gh release creates/uploads/publishes verified assets.\n'
  fi
}

st_local() {
  guard_outward local
  outward bash "$root/desktop/install.sh"
  outward "$py" -m tests.desktop "$staging/local-app" --launcher "$HOME/.local/bin/franok" \
    --seed-cache "$weights/model.q8"
}

if [[ ${selected[0]} != preflight ]]; then st_preflight; fi
for stage in "${selected[@]}"; do
  printf '\n== %s ==\n' "$stage"
  "st_$stage"
done
printf '\nCompleted %s in %s\n' "$mode" "$staging"
