#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dry=0 hook=0
for option do
  case $option in
    --dry-run) dry=1 ;;
    --update-hook) hook=1 ;;
    *) echo "Unknown option: $option" >&2; exit 2 ;;
  esac
done
if ((!dry)); then
  [[ $(git branch --show-current) == main && -z $(git status --porcelain) ]] || { echo 'Commit release changes on main first.' >&2; exit 1; }
fi
rev=$(git rev-parse HEAD)
print_cmd() { printf 'DRY RUN:'; printf ' %q' "$@"; printf '\n'; }
if ((hook)); then
  remote=$(git remote get-url namecheap)
  [[ $remote =~ ^(namecheap-git):(/[a-zA-Z0-9/._-]+\.git)$ ]] || { echo 'Unexpected Namecheap Git remote' >&2; exit 1; }
  host=${BASH_REMATCH[1]}
  hooks=${BASH_REMATCH[2]}/hooks
  cmd="set -eu; cd '$hooks'; pending=\$(mktemp .franok-hook.XXXXXXXX); trap 'rm -f -- \"\$pending\"' EXIT; cat > \"\$pending\"; bash -n \"\$pending\"; chmod 755 \"\$pending\"; mv -- \"\$pending\" post-receive"
  if ((dry)); then
    printf 'DRY RUN: ssh %q %q < %q\n' "$host" "$cmd" "$PWD/deploy/post-receive"
  else
    # shellcheck disable=SC2029
    ssh "$host" "$cmd" < deploy/post-receive
  fi
fi
verify=(curl --fail --silent --show-error --connect-timeout 15 --max-time 60 "https://franok.yunusemrevurgun.com/revision.txt?rev=$rev")
if ((dry)); then
  print_cmd git push origin main
  print_cmd git push namecheap main
  print_cmd "${verify[@]}"
else
  git push origin main
  git push namecheap main
  [[ $("${verify[@]}") == "$rev" ]]
  echo "Verified $rev"
fi
