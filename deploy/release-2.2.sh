#!/usr/bin/env bash
# Prepare and publish the Franok 2.2.0 Thread release; dry run is the default and publishing is an explicit opt-in.
set -euo pipefail
caller=$PWD
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd -- "$root"
version=2.2.0
tag=v$version
# The 2.0.0 base weights are unchanged and stay on Hugging Face; web/release.json must keep pointing at this revision.
weights_revision=fd3239199d81997c10beca8ba054db4c9b9ab14a
weights_tag=v2.0.0
site_url=https://franok.yunusemrevurgun.com
repo=yunusemrejr/Franok
py=$root/.venv/bin/python
notes=$root/docs/releases/$version.md
deb_name=franok_${version}_amd64.deb
stages=(preflight stage deb thread installer site source github local)
mode='dry-run'
staging='' seed_weights=''
selected=()

usage() {
  cat <<EOF
Usage: bash $0 [--dry-run | --publish] [options] [STAGE...]
  --staging DIR        Reuse an earlier staging directory (/tmp/franok-$version-*). Default: a new /tmp directory.
  --seed-weights FILE  Local Franok 2 weight file (model.q4, model.q8 or model.f16 of the 2.0.0 release) for the offline
                       'local' smoke test; its SHA-256 must match web/release.json. Without it the smoke test downloads
                       the Q4 weights from Hugging Face.
  --check-web DIR      Follow the local references of a web bundle from its index.html and exit.

Stages (default order):
  preflight  On main; package.json and web/release.json at $version (bump them yourself, the script never edits them);
             clean tree; base weights files unchanged since $weights_tag and pinned to HF $weights_revision, size-checked on HF;
             web/thread/thread.json and thread.bin present, format franok-thread-v1, their SHA-256 and size equal to the
             manifest and the release.json thread entry; deploy/post-receive and deploy/htaccess ready; tools and, when
             publishing, the HF, ModelScope and Namecheap logins.
  stage      Copy the web/ tree of HEAD into the staging directory (the working tree in a dry run), check its weight pins,
             its bundle references, web/mind/**, the Thread files (web/thread/*, thread.mjs, thread-worker.mjs,
             mind/converse.mjs) and every .mjs file, and point release.json at the $version installer.
  deb        Build and seal $deb_name from the staged tree; extract it and verify it equals the staged tree,
             web/mind/** and its knowledge JSON and the Thread files included; write the receipt into the staged
             release.json and installer.json.
  thread     Upload web/thread/thread.json and thread.bin (and, when present, docs/thread-metrics.json and
             docs/thread.md) of the staged tree to HF $repo under releases/$tag/thread/, download them back and verify
             SHA-256; mirror the same files and path to ModelScope $repo and verify them the same way.
  installer  Mirror $deb_name on HF (desktop/) and have Namecheap fetch it and verify its SHA-256; check the mirror.
  site       Push main to origin and namecheap (the hook publishes /r/<rev>/ and the entry point), then verify through
             Cloudflare: revision.txt, the entry point's <base>, isolation headers, /downloads/ubuntu, and every web/ file of
             HEAD (release.json at version $version, mind/mind.mjs and mind/knowledge/facts.json included) against the commit.
  source     Mirror the committed Git tree under releases/$tag/source on HF.
  github     Tag $tag from docs/releases/$version.md and push it; the tag starts .github/workflows/ubuntu-release.yml, which
             publishes the GitHub release with $deb_name and SHA256SUMS. The stage waits for both assets and checks them.
  local      Install the source launcher (desktop/install.sh) and smoke-test it with an isolated profile.

Order of a release:
  1. Commit the app-layer work and the version bump on main.
  2. bash $0 --publish preflight stage deb          (builds in a /tmp staging directory, prints it)
  3. Commit the sealed receipt the deb stage prints: web/release.json and web/installer.json with the installer
     file, version, url, bytes and sha256. As in 2.0, this is a committed change that must exist before the site push, and
     the tag workflow reads the same two files at the tag.
  4. bash $0 --publish --staging DIR thread installer site source github local
     (thread and installer publish only from the committed tree, so they follow step 3.)

No base model weights are exported, built or uploaded. Hugging Face keeps them under releases/v2.0.0. The uploads are the
Thread files (HF and ModelScope, tools/release_thread.py), the installer and the source mirror (HF). ModelScope needs a
prior login: uv run --with modelscope modelscope login

Dry-run never uploads, tags, pushes, deploys, installs or modifies tracked repo files. It builds in a /tmp staging directory.
EOF
}

die() { printf '%s\n' "$*" >&2; exit 1; }
note() { printf 'NOTE: %s\n' "$*"; }
# Paths given on the command line are relative to the directory the script was started from.
from_caller() { case $1 in /*) realpath -m -- "$1" ;; *) realpath -m -- "$caller/$1" ;; esac; }
existing_dir() { local path; path=$(from_caller "$1"); [[ -d $path ]] || die "Not a directory: $path"; printf '%s\n' "$path"; }
print_cmd() { printf 'DRY RUN:'; printf ' %q' "$@"; printf '\n'; }
outward() { if [[ $mode == dry-run ]]; then print_cmd "$@"; else "$@"; fi; }
stage_selected() { [[ " ${selected[*]} " == *" $1 "* ]]; }
# A failed network check stops a publication and only warns in a dry run.
soft_die() { if [[ $mode == publish ]]; then die "$*"; else note "$*"; fi; }
json_get() { "$py" -I -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))[sys.argv[2]])' "$1" "$2"; }

if [[ ${1:-} == --check-web ]]; then
  [[ $# == 2 ]] || die 'Usage: --check-web DIR'
  "$py" -I deploy/check_bundle.py "$(existing_dir "$2")" source
  exit
fi

while (($#)); do
  case $1 in
    --help|-h) usage; exit 0 ;;
    --dry-run) mode='dry-run'; shift ;;
    --publish) mode=publish; shift ;;
    --staging|--seed-weights)
      (($# >= 2)) && [[ -n $2 ]] || die "Missing value for $1"
      case $1 in
        --staging) staging=$(existing_dir "$2") ;;
        --seed-weights) seed_weights=$(from_caller "$2"); [[ -f $seed_weights ]] || die "Not a file: $seed_weights" ;;
      esac
      shift 2 ;;
    preflight|stage|deb|thread|installer|site|source|github|local) selected+=("$1"); shift ;;
    *) die "Unknown option or stage: $1 (see --help)" ;;
  esac
done
((${#selected[@]})) || selected=("${stages[@]}")

if [[ -z $staging ]]; then
  staging=$(mktemp -d "/tmp/franok-$version-XXXXXXXX")
  printf '%s\n' "$mode" > "$staging/mode"
else
  [[ -O $staging && $staging == /tmp/franok-$version-* && -f $staging/mode ]] || die "Not a Franok $version release staging directory."
  [[ $(<"$staging/mode") == "$mode" ]] || die 'Do not reuse a dry-run staging directory for publication.'
fi

web=$staging/web
deb=$staging/$deb_name
hf=(env HF_HUB_DISABLE_PROGRESS_BARS=1 "$py" -m tools.release_v2_hf)
# ModelScope needs its own package, so the thread mirror runs through uv; the other targets use the repository Python.
thread_hf=(env HF_HUB_DISABLE_PROGRESS_BARS=1 FRANOK_RELEASE_CHAIN=1 "$py" tools/release_thread.py --target hf)
thread_ms=(env FRANOK_RELEASE_CHAIN=1 uv run --no-project --with modelscope python3 tools/release_thread.py --target modelscope)
dry=()
if [[ $mode == dry-run ]]; then dry=(--dry-run); fi

printf '%s: %s\n' "$mode" "$staging"

# Runs before every outward stage, including resumed runs. Publishing needs clean main at the release version and
# the committed web/ tree equal to the staged one (the sealed receipt is committed before installer).
guard_outward() {
  local stage_name=$1
  printf 'Guard (%s): main branch, clean tree, version == %s, staged web equals web/\n' "$stage_name" "$version"
  [[ $(git branch --show-current) == main ]] || die "Stage $stage_name publishes: switch to main first."
  if [[ $mode == publish ]]; then
    [[ -z $(git status --porcelain) ]] || die "Stage $stage_name publishes: commit or clean working tree on main first."
    [[ $(json_get package.json version) == "$version" ]] || die "Stage $stage_name publishes: package.json version is not $version."
    [[ $(json_get web/release.json version) == "$version" ]] || die "Stage $stage_name publishes: web/release.json version is not $version."
    [[ -d $web ]] || die "Stage $stage_name publishes: missing staged web directory $web (run stage and deb)."
    diff -qr -- "$web" "$root/web" ||
      die 'Commit the exact staged web tree before publishing: copy the sealed release.json and installer.json into web/ and commit.'
  fi
}

check_post_receive() {
  local hook=$root/deploy/post-receive active
  [[ -f $hook ]] || { note "missing $hook"; return 1; }
  active=$(sed -E 's/[[:space:]]*#.*$//' "$hook" | grep -Ev '^[[:space:]]*$' || true)
  # The hook archives the whole web/ tree, so subfolders such as mind/ come along; it must not filter files.
  grep -Fq 'git archive "$rev" web' <<<"$active" || { note 'deploy/post-receive does not archive the whole web/ tree.'; return 1; }
  grep -Eq '(^|[^[:alnum:]_-])v2/' <<<"$active" && grep -Eq '(^|[^[:alnum:]_-])v2-logic([^[:alnum:]_]|$)' <<<"$active" ||
    { note 'deploy/post-receive does not verify the v2/ and v2-logic/ manifests.'; return 1; }
  if grep -Eq 'model-f32\.json' <<<"$active" && ! grep -Eq '^[[:space:]]*elif\b' <<<"$active"; then
    note 'deploy/post-receive hard-requires 0.8 model-f32.json alongside v2.'
    return 1
  fi
}

check_htaccess() {
  grep -Fq "RewriteRule ^downloads/ubuntu/?\$ /downloads/$deb_name [R=302,L]" "$root/deploy/htaccess" ||
    die "deploy/htaccess: the stable /downloads/ubuntu redirect must point to $deb_name."
}

# Every file the web app loads under mind/ must be staged, and the knowledge tables must be valid JSON.
verify_mind() {
  "$py" -I - "$1" <<'PY'
import json, sys
from pathlib import Path

web = Path(sys.argv[1]).resolve(strict=True)
mind = web / 'mind'
assert (mind / 'mind.mjs').is_file(), 'missing mind/mind.mjs'
tables = sorted((mind / 'knowledge').glob('*.json'))
assert (mind / 'knowledge' / 'facts.json').is_file(), 'missing mind/knowledge/facts.json'
for table in tables:
    data = json.loads(table.read_text(encoding='utf-8'))
    assert data, f'empty knowledge table {table.name}'
modules = sorted(mind.glob('*.mjs'))
print(f'mind/: {len(modules)} modules, {len(tables)} knowledge tables, all valid')
PY
}

# The Thread network, its inference modules and the conversation layer must be in the bundle, and the weights must equal
# their manifest and the release.json thread entry.
verify_thread() {
  local file
  for file in thread/thread.json thread/thread.bin thread.mjs thread-worker.mjs mind/converse.mjs; do
    [[ -s $1/$file ]] || die "Missing $file in $1"
  done
  "$py" tools/release_thread.py --check --web "$1"
}

check_js_syntax() {
  local file count=0
  while IFS= read -r -d '' file; do
    node --check -- "$file" || die "Syntax error in $file"
    count=$((count + 1))
  done < <(find "$1" -name '*.mjs' -type f -print0)
  printf 'Syntax OK: %s .mjs files in %s\n' "$count" "$1"
}

st_preflight() {
  [[ $(git branch --show-current) == main ]] || die 'Switch to main first.'
  [[ -x $py ]] || die 'Missing the repository Python environment.'
  local cmd
  for cmd in node dpkg-deb desktop-file-validate sha256sum curl git ssh; do
    command -v "$cmd" >/dev/null || die "Missing $cmd"
  done
  if [[ $mode == publish ]] && stage_selected thread; then command -v uv >/dev/null || die 'Missing uv (the ModelScope mirror runs through it).'; fi
  if stage_selected deb || stage_selected local; then
    [[ -x $root/node_modules/electron/dist/electron ]] || die 'The pinned Electron distribution is not installed.'
  fi
  local pv rv
  pv=$(json_get package.json version)
  rv=$(json_get web/release.json version)
  [[ $pv == "$version" ]] || die "package.json version is $pv, expected $version. Bump it (this script does not edit it)."
  [[ $rv == "$version" ]] || die "web/release.json version is $rv, expected $version. Bump it (this script does not edit it)."
  [[ $(json_get web/release.json revision) == "$weights_revision" ]] ||
    die "web/release.json revision is not the published weights revision $weights_revision."
  # Same weights as 2.0.0: manifests, tokenizers and the legacy root copies equal the $weights_tag tree.
  git rev-parse -q --verify "refs/tags/$weights_tag^{commit}" >/dev/null || die "Missing tag $weights_tag to compare the weights files against."
  git diff --quiet "$weights_tag" -- web/v2 web/v2-logic web/tokenizer.json web/model-q4.json web/model-q8.json web/model-f16.json ||
    die "Weights manifests or tokenizers differ from $weights_tag; $version must keep the 2.0.0 weights."
  verify_thread "$root/web"
  local ignored dirty
  ignored=$(git ls-files -o -i --exclude-standard -- web)
  [[ -z $ignored ]] || die "Git-ignored files inside web/ would be missing from the commit: ${ignored//$'\n'/ }"
  dirty=$(git status --porcelain | wc -l)
  if ((dirty)); then
    if [[ $mode == publish ]]; then die "Commit or clean the working tree on main first ($dirty changed paths)."; fi
    note "$dirty uncommitted paths: this dry run stages the working-tree web/; publishing stages the committed tree of HEAD."
  fi
  # The deterministic app-layer suites are plain Node scripts that finish in seconds; a failure stops a publication.
  local suite
  for suite in tests/mind_*.mjs; do
    if node -- "$suite" >"$staging/suite.log" 2>&1; then
      printf '%s: %s\n' "$suite" "$(tail -n 1 "$staging/suite.log" | cut -c1-110)"
    else
      tail -n 5 "$staging/suite.log" >&2
      soft_die "$suite failed."
    fi
  done
  git remote get-url origin >/dev/null || die 'Missing the origin remote.'
  git remote get-url namecheap >/dev/null || die 'Missing the namecheap remote.'
  if stage_selected github && [[ ! -s $notes ]]; then
    [[ $mode == dry-run ]] || die "Missing release notes: $notes"
    note "release notes required before tagging: $notes"
  fi
  if stage_selected site; then
    check_htaccess
    check_post_receive || soft_die 'Update deploy/post-receive before publishing the site.'
  fi
  if [[ -n $seed_weights ]]; then
    "$py" -I - "$root/web/release.json" "$seed_weights" <<'PY'
import hashlib, json, sys
from pathlib import Path
release = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
seed = Path(sys.argv[2])
fmt = seed.suffix.lstrip('.')
asset = release['models']['v2']['formats'].get(fmt)
if asset is None:
    raise SystemExit(f'--seed-weights must be a model.q4, model.q8 or model.f16 file, got {seed.name}')
with seed.open('rb') as f:
    digest = hashlib.file_digest(f, 'sha256').hexdigest()
if (digest, seed.stat().st_size) != (asset['sha256'], asset['bytes']):
    raise SystemExit(f'--seed-weights {seed.name} does not match web/release.json models.v2 {fmt}')
PY
  fi
  # The published weights must still be reachable at the pinned revision with the recorded sizes (read-only HEAD requests).
  local url bytes got
  while read -r bytes url; do
    got=$(curl --silent --head --location --fail --connect-timeout 15 --max-time 60 "$url" |
      tr -d '\r' | awk 'tolower($1) == "content-length:" { n = $2 } END { print n }') || got=''
    if [[ $got == "$bytes" ]]; then
      printf 'HF weight OK: %s bytes %s\n' "$bytes" "${url#*/releases/}"
    else
      soft_die "HF weight ${url#*/releases/}: expected $bytes bytes, got '${got:-no answer}'."
    fi
  done < <("$py" -I - "$root/web/release.json" <<'PY'
import json, sys
release = json.load(open(sys.argv[1], encoding='utf-8'))
for model in release['models'].values():
    for asset in model['formats'].values():
        print(asset['bytes'], asset['url'])
PY
  )
  if [[ $mode == publish ]]; then
    if stage_selected thread; then
      "$py" tools/release_thread.py --check-login --target hf
      "${thread_ms[@]}" --check-login
    fi
    if stage_selected installer || stage_selected source; then
      "$py" -c 'from huggingface_hub import HfApi; HfApi().whoami()' >/dev/null 2>&1 || die 'Hugging Face login missing or invalid.'
    fi
    if stage_selected installer || stage_selected site; then
      ssh -o BatchMode=yes -o ConnectTimeout=15 namecheap-git true || die 'Cannot reach namecheap-git over SSH.'
    fi
  fi
  printf 'Preflight OK: %s, weights %s@%s\n' "$version" "$weights_tag" "${weights_revision:0:12}"
}

st_stage() {
  [[ $web == "$staging"/web ]] || die 'Unexpected staging layout.'
  rm -rf -- "$web" "$deb" "$staging/SHA256SUMS"
  mkdir -p -- "$web"
  if [[ $mode == publish ]]; then
    git archive HEAD web | tar -x -C "$web" --strip-components=1
  else
    cp -a -- "$root/web/." "$web/"
  fi
  "${hf[@]}" stage-app "$web" --version "$version" --weights-revision "$weights_revision"
  "$py" -I deploy/check_bundle.py "$web"
  verify_mind "$web"
  verify_thread "$web"
  check_js_syntax "$web"
}

st_deb() {
  [[ -s $web/release.json ]] || die 'Run stage first.'
  if [[ ! -s $deb ]]; then
    "$py" desktop/package.py --web "$web" --out "$staging"
  fi
  "${hf[@]}" seal-v2 "$web" "$deb" --version "$version"
  [[ $(dpkg-deb -f "$deb" Version) == "$version" && $(dpkg-deb -f "$deb" Architecture) == amd64 ]] ||
    die 'Wrong package metadata.'
  local qa app
  qa=$(mktemp -d "$staging/desktop-XXXXXXXX")
  printf 'Package QA: %s\n' "$qa"
  dpkg-deb -x "$deb" "$qa/extracted"
  app=$qa/extracted/opt/franok
  # The packaged web tree equals the staged one, so every web/mind/** file and knowledge table is in the package.
  diff -qr --exclude=release.json --exclude=installer.json "$web" "$app/resources/app/web"
  verify_mind "$app/resources/app/web"
  verify_thread "$app/resources/app/web"
  "$py" -I - "$web/release.json" "$app/resources/app/web/release.json" "$web/installer.json" "$deb" <<'PY'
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
  rm -rf -- "$qa"
  printf '\n%sSealed receipt in %s: web/release.json and web/installer.json. Commit it before installer:\n' \
    "$([[ $mode == dry-run ]] && printf 'DRY RUN: ')" "$web"
  printf '  cp -- %q %q %q/web/\n' "$web/release.json" "$web/installer.json" "$root"
  printf '  git add web/release.json web/installer.json && git commit -m %q\n' "Seal the Franok $version installer receipt"
  printf '  bash deploy/release-2.2.sh --publish --staging %q thread installer site source github local\n' "$staging"
}

# Mirrors the staged Thread files on HF and ModelScope; the upload is read back and compared by SHA-256 on both.
st_thread() {
  guard_outward thread
  [[ -s $web/release.json ]] || die 'Run stage first.'
  verify_thread "$web"
  if [[ $mode == dry-run ]]; then
    "$py" tools/release_thread.py --dry-run --web "$web"
  else
    "${thread_hf[@]}" --publish --web "$web"
    "${thread_ms[@]}" --publish --web "$web"
  fi
}

# Cheap checks of the Namecheap mirror: size by HEAD, digest by the .sha256 file the fetch command writes.
verify_installer_mirror() {
  local hash=$1 size=$2 got
  got=$(curl --silent --head --location --fail --connect-timeout 15 --max-time 60 "$site_url/downloads/$deb_name?v=$hash" |
    tr -d '\r' | awk 'tolower($1) == "content-length:" { n = $2 } END { print n }')
  [[ $got == "$size" ]] || die "Namecheap mirror serves $got bytes of $deb_name, expected $size."
  [[ $(curl --silent --fail --connect-timeout 15 --max-time 60 "$site_url/downloads/$deb_name.sha256?v=$hash") == "$hash  $deb_name" ]] ||
    die "Namecheap $deb_name.sha256 does not hold the sealed digest."
  printf 'Namecheap mirror OK: %s bytes, sha256 %s\n' "$size" "$hash"
}

st_installer() {
  guard_outward installer
  local hash size oid remote url command
  if [[ $mode == dry-run && ! -s $deb ]]; then
    print_cmd "${hf[@]}" installer-v2 --version "$version" "$deb"
    printf 'DRY RUN: ssh namecheap-git <fetch & verify %s in franok.yunusemrevurgun.com/downloads>\n' "$deb_name"
    return
  fi
  [[ -s $deb && -s $web/installer.json ]] || die 'Run deb stage first to build and seal the installer.'
  hash=$(sha256sum "$deb" | cut -d' ' -f1)
  size=$(stat -c %s "$deb")
  "$py" -I - "$web/installer.json" "$deb_name" "$hash" "$size" <<'PY'
import json, sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
if (r['file'], r['sha256'], str(r['bytes'])) != tuple(sys.argv[2:]):
    raise SystemExit('Installer does not match the web receipt')
PY
  if [[ $mode == dry-run ]]; then
    "${hf[@]}" installer-v2 --version "$version" --dry-run "$deb"
    oid='<HF installer upload commit SHA>'
  else
    oid=$("${hf[@]}" installer-v2 --version "$version" "$deb")
    [[ $oid =~ ^[0-9a-f]{40}$ ]] || die 'HF installer upload returned no commit SHA.'
  fi
  remote='franok.yunusemrevurgun.com/downloads'
  url="https://huggingface.co/$repo/resolve/$oid/desktop/$deb_name"
  command="set -eu
mkdir -p '$remote'
cd '$remote'
if ! printf '%s  %s\n' '$hash' '$deb_name' | sha256sum -c - >/dev/null 2>&1; then
  pending=\$(mktemp '.$deb_name.XXXXXXXX.part')
  trap 'rm -f -- \"\$pending\"' EXIT
  curl --fail --location --silent --show-error --retry 3 --connect-timeout 20 --max-time 900 --output \"\$pending\" '$url'
  printf '%s  %s\n' '$hash' \"\$pending\" | sha256sum -c -
  chmod 644 \"\$pending\"
  mv -- \"\$pending\" '$deb_name'
fi
printf '%s  %s\n' '$hash' '$deb_name' > '$deb_name.sha256'"
  if [[ $mode == dry-run ]]; then
    printf 'DRY RUN: ssh namecheap-git %q\n' "$command"
    printf 'DRY RUN: verify %s/downloads/%s is %s bytes and %s.sha256 holds %s\n' "$site_url" "$deb_name" "$size" "$deb_name" "$hash"
  else
    # shellcheck disable=SC2029
    ssh namecheap-git "$command"
    verify_installer_mirror "$hash" "$size"
  fi
}

# Fetches every web/ file of HEAD from the public revision path (through Cloudflare, with a cache-busting query) and
# compares its bytes with the commit; also the entry point, its headers and the stable download redirect.
verify_live() {
  local rev base file want got entry headers location failed=0 count=0
  rev=$(git rev-parse HEAD)
  base=$site_url/r/$rev
  entry=$(curl --silent --fail --connect-timeout 15 --max-time 60 "$site_url/?rev=$rev")
  grep -Fq "<base href=\"/r/$rev/\">" <<<"$entry" || die "The live entry point does not carry <base href=\"/r/$rev/\">."
  headers=$(curl --silent --head --fail --connect-timeout 15 --max-time 60 "$site_url/?rev=$rev" | tr -d '\r' | tr 'A-Z' 'a-z')
  grep -Fq 'cross-origin-opener-policy: same-origin' <<<"$headers" || die 'The live site lost Cross-Origin-Opener-Policy.'
  grep -Fq 'cross-origin-embedder-policy: require-corp' <<<"$headers" || die 'The live site lost Cross-Origin-Embedder-Policy.'
  location=$(curl --silent --head --connect-timeout 15 --max-time 60 "$site_url/downloads/ubuntu" | tr -d '\r' | awk 'tolower($1) == "location:" { print $2 }')
  [[ $location == */downloads/$deb_name ]] || die "/downloads/ubuntu redirects to '${location:-nothing}', expected $deb_name."
  while IFS= read -r file; do
    want=$(git show "HEAD:web/$file" | sha256sum | cut -d' ' -f1)
    got=$(curl --silent --fail --location --retry 2 --connect-timeout 15 --max-time 90 "$base/$file?v=$rev" | sha256sum | cut -d' ' -f1) || got=missing
    count=$((count + 1))
    if [[ $got != "$want" ]]; then printf 'LIVE MISMATCH: %s (live %s, commit %s)\n' "$file" "$got" "$want" >&2; failed=1; fi
  done < <(git ls-tree -r --name-only HEAD web | sed 's#^web/##')
  ((!failed)) || die "Live files differ from commit ${rev:0:12}."
  for file in mind/mind.mjs mind/knowledge/facts.json mind/converse.mjs thread.mjs thread-worker.mjs thread/thread.json thread/thread.bin; do
    git cat-file -e "HEAD:web/$file" || die "web/$file is not in the commit."
  done
  [[ $(curl --silent --fail --connect-timeout 15 --max-time 60 "$base/release.json?v=$rev" | "$py" -I -c 'import json,sys; print(json.load(sys.stdin)["version"])') == "$version" ]] ||
    die "Live release.json does not report version $version."
  printf 'Live OK: %s files at %s/r/%s/ equal the commit; release.json reports %s; the mind/ modules, knowledge tables and thread/ files are served.\n' \
    "$count" "$site_url" "$rev" "$version"
}

st_site() {
  guard_outward site
  bash deploy/publish.sh "${dry[@]}" --update-hook
  if [[ $mode == dry-run ]]; then
    printf 'DRY RUN: verify %s/r/<HEAD>/ for every web/ file of HEAD (release.json == %s, mind/mind.mjs, mind/knowledge/facts.json, thread/thread.bin), the entry <base>, COOP/COEP and /downloads/ubuntu -> %s\n' \
      "$site_url" "$version" "$deb_name"
  else
    verify_live
  fi
}

st_source() {
  guard_outward source
  "${hf[@]}" source-v2 --version "$version" "${dry[@]}"
}

# Polls the public GitHub release until the workflow has published the installer and its checksum file.
verify_github_release() {
  local hash=$1 size=$2 base got
  base=https://github.com/$repo/releases/download/$tag
  for _ in $(seq 1 45); do
    if [[ $(curl --silent --fail --location --connect-timeout 15 --max-time 60 "$base/SHA256SUMS" 2>/dev/null || true) == "$hash  $deb_name" ]]; then
      got=$(curl --silent --head --location --fail --connect-timeout 15 --max-time 60 "$base/$deb_name" |
        tr -d '\r' | awk 'tolower($1) == "content-length:" { n = $2 } END { print n }')
      [[ $got == "$size" ]] || die "GitHub release serves $got bytes of $deb_name, expected $size."
      printf 'GitHub release OK: %s and SHA256SUMS at %s\n' "$deb_name" "$base"
      return
    fi
    sleep 20
  done
  die "The $tag release has no matching $deb_name and SHA256SUMS after 15 minutes; check the Publish Ubuntu installer workflow run."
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
    printf 'DRY RUN: tag %s triggers ubuntu-release.yml to publish %s and SHA256SUMS; then wait for both at github.com/%s/releases/download/%s/.\n' \
      "$tag" "$deb_name" "$repo" "$tag"
  else
    verify_github_release "$(json_get web/installer.json sha256)" "$(json_get web/installer.json bytes)"
  fi
}

st_local() {
  guard_outward local
  local seed=()
  if [[ -n $seed_weights ]]; then seed=(--seed-cache "$seed_weights"); fi
  outward bash "$root/desktop/install.sh"
  outward "$py" -m tests.desktop "$staging/local-app" --launcher "$HOME/.local/bin/franok" "${seed[@]}"
  if [[ $mode == publish ]]; then
    [[ $(json_get "$staging/local-app/receipt.json" version) == "$version" ]] || die "The smoke test ran version other than $version."
    printf 'Local app OK: %s\n' "$staging/local-app/receipt.json"
  fi
}

if [[ ${selected[0]} != preflight ]]; then st_preflight; fi
for stage in "${selected[@]}"; do
  printf '\n== %s ==\n' "$stage"
  "st_$stage"
done
printf '\nCompleted %s in %s\n' "$mode" "$staging"
