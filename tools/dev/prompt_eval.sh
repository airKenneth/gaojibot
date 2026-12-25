#!/usr/bin/env bash
# Run tools/dev/prompt_eval.py on the host where gaoji runs, with this checkout's code
# (uncommitted edits included) and the running service's settings. Nothing is deployed or
# sent to a chat, and no key leaves the host. Usage: tools/dev/prompt_eval.sh root@<host> [options]
set -euo pipefail
target=${1:?usage: tools/dev/prompt_eval.sh root@<host> [options]}
shift
cd "$(dirname "$0")/../.."
remote='set -euo pipefail
export PATH=/run/current-system/sw/bin:$PATH
dir=$(mktemp -d); trap "rm -rf $dir" EXIT; chmod 755 "$dir"
tar -xf - -C "$dir"; cd "$dir"
pid=$(systemctl show -p MainPID --value gaoji); user=$(systemctl show -p User --value gaoji)
python=$(tr "\0" "\n" < "/proc/$pid/cmdline" | head -1)
mapfile -d "" -t settings < <(grep -zv "^AI_POSTGRES_DSN=" "/proc/$pid/environ")
runuser -u "${user:-root}" -- env -i "${settings[@]}" PYTHONDONTWRITEBYTECODE=1 "$python" tools/dev/prompt_eval.py "$@"'
git ls-files -z --cached --others --exclude-standard src skills tools | COPYFILE_DISABLE=1 tar --no-xattrs --null -T - -cf - |
    ssh "$target" "bash -c $(printf '%q' "$remote") prompt_eval ${*:+$(printf '%q ' "$@")}"
