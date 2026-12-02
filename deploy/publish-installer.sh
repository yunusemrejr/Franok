#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dry=0
if [[ ${1:-} == --dry-run ]]; then dry=1; shift; fi
[[ $# == 2 ]] || { echo 'Usage: publish-installer.sh [--dry-run] DEB WEB_RECEIPT' >&2; exit 2; }
deb=$(realpath -e -- "$1")
name=${deb##*/}
[[ $name == franok_0.7.0_amd64.deb ]] || { echo 'Unexpected installer filename' >&2; exit 1; }
hash=$(sha256sum "$deb" | cut -d' ' -f1)
python3 - "$2" "$name" "$hash" "$(stat -c %s "$deb")" <<'PY'
import json, sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text())
if (r['file'], r['sha256'], str(r['bytes'])) != tuple(sys.argv[2:]):
    raise SystemExit('Installer does not match the web receipt')
PY
upload=(env HF_HUB_DISABLE_PROGRESS_BARS=1 "$PWD/.venv/bin/python" -m tools.release_hf installer-echo "$deb")
if ((dry)); then
  printf 'DRY RUN:'; printf ' %q' "${upload[@]}"; printf '\n'
  oid='<HF installer upload commit SHA>'
else
  oid=$("${upload[@]}")
  [[ $oid =~ ^[0-9a-f]{40}$ ]] || { echo 'HF installer upload returned no commit SHA' >&2; exit 1; }
fi
remote='franok.yunusemrevurgun.com/downloads'
url="https://huggingface.co/yunusemrejr/Franok/resolve/$oid/desktop/$name"
# Stream only the tiny command, not the installer. The host fetches the verified HF blob.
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
if ((dry)); then
  printf 'DRY RUN: ssh namecheap-git %q\n' "$command"
else
  # shellcheck disable=SC2029
  ssh namecheap-git "$command"
fi
