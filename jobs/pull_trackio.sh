#!/usr/bin/env bash
# Pull the latest Trackio snapshot of a RunPod ACT sweep or DP run from the private HF Bucket (#17) and
# swap it in atomically for a local dashboard. Login node, Hub read only; repeat to refresh.
#   jobs/pull_trackio.sh <pod id> [--check [--json]]
#   jobs/pull_trackio.sh <pod id> --watch [--every MIN] [--env cloud/act.env.json]
# The local copy is $TRACKIO_LIVE_ROOT/<pod id>/trackio, a symlink to the newest snapshot; the
# previous snapshot is kept for a dashboard that is still reading it. --check runs
# jobs/check_trackio.py on the new snapshot. Set FIL_TRACKIO_PROJECT=franka-square-dp for a DP pod.
# --watch repeats pull + check every MIN minutes (default 10, fractions allowed) and prints one
# `HH:MM` (Europe/Berlin) line per round until the pod is gone (`runpodctl pod get`, read-only; final pull +
# check, exit 0, or 1 on an ERROR or failed final pull) or FIL_MAX_SECONDS of the env JSON + 30 min
# have passed since the watch started (exit 2). A failed pull or check never ends the watch.
set -euo pipefail

pod=${1:?usage: jobs/pull_trackio.sh <pod id> [--check [--json]] | --watch [--every MIN] [--env FILE]}
shift
bucket=${FIL_TRACKIO_BUCKET:-Hsiang-Lin/fil-square-act-trackio-bucket}
project=${FIL_TRACKIO_PROJECT:-franka-square-act}
root=${TRACKIO_LIVE_ROOT:-$HPCWORK/franka-il/runs/trackio_live}/$pod
python=${FIL_TOOLS_PYTHON:-$HOME/.local/share/franka-hf-tools/bin/python}
here=$(cd "$(dirname "$0")" && pwd)

if [[ "${1:-}" == --watch ]]; then
    shift
    every=10 env_file=$here/../cloud/act.env.json
    while (( $# )); do
        case $1 in
            --every) every=${2:?--every needs minutes}; shift 2 ;;
            --env) env_file=${2:?--env needs a file}; shift 2 ;;
            *) echo "unknown watch option: $1" >&2; exit 2 ;;
        esac
    done
    interval=$(awk -v m="$every" 'BEGIN { if (m + 0 <= 0) exit 1; printf "%.3f", m * 60 }') \
        || { echo "--every must be a positive number of minutes" >&2; exit 2; }
    max=$(python3 -c 'import json, sys; print(int(json.load(open(sys.argv[1]))["FIL_MAX_SECONDS"]))' "$env_file") \
        || { echo "cannot read FIL_MAX_SECONDS from $env_file" >&2; exit 2; }
    limit=$((max + ${FIL_WATCH_GRACE_SECONDS:-1800}))
    stamp() { TZ=Europe/Berlin date +%H:%M; }
    round() {  # one pull + check; prints the single result line (without time)
        local out rc
        if ! out=$("$BASH" "$0" "$pod" 2>&1); then
            echo "PULL-FAILED $(tail -n 1 <<<"$out" | cut -c1-160)"; return 1
        fi
        rc=0; out=$("$python" "$here/check_trackio.py" "$root/trackio" --project "$project" 2>&1) || rc=$?
        if (( rc > 1 )) || [[ -z $out ]]; then
            echo "PULL-FAILED check exited $rc: $(tail -n 1 <<<"$out" | cut -c1-160)"; return 1
        fi
        paste -sd'|' <<<"$out" | sed 's/|/ | /g'
        return "$rc"
    }
    pod_state() {  # same query and not_found test as cloud/watch_pod.sh: gone, present or unreachable
        local out
        if out=$(runpodctl pod get "$pod" 2>&1) && python3 -c 'import json, sys; json.loads(sys.stdin.read())' <<<"$out" 2>/dev/null \
            && ! grep -q '"not_found"' <<<"$out"; then
            echo present
        elif grep -q '"not_found"' <<<"$out"; then
            echo gone
        else
            echo unreachable
        fi
    }
    start=$SECONDS misses=0
    while true; do
        echo "$(stamp) $(round)"
        case $(pod_state) in
            gone)
                rc=0; line=$(round) || rc=$?
                echo "$(stamp) END pod gone | $line"
                exit $(( rc == 0 ? 0 : 1 )) ;;
            present) misses=0 ;;
            unreachable) misses=$((misses + 1)); (( misses == 3 )) && echo "$(stamp) WARN runpodctl unreachable" ;;
        esac
        left=$((limit - (SECONDS - start)))
        if (( left <= 0 )); then
            echo "$(stamp) END timeout after $(awk -v s="$limit" 'BEGIN { printf "%g", s / 3600 }') h; pod still present"
            exit 2
        fi
        sleep "$(awk -v i="$interval" -v l="$left" 'BEGIN { print (i < l ? i : l) }')"
    done
fi

mkdir -p "$root"
new=$(mktemp -d "$root/.pull-XXXXXX")
trap 'rm -rf "$new"' EXIT
hf buckets sync "hf://buckets/$bucket/runs/$pod/trackio" "$new" > /dev/null
"$python" - "$new" <<'PY'
import sqlite3, sys
from pathlib import Path

databases = sorted(Path(sys.argv[1]).glob("*.db"))
if not databases:
    raise SystemExit("no Trackio database in the bucket path yet")
for database in databases:
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
        check = connection.execute("PRAGMA quick_check").fetchone()[0]
    if check != "ok":
        raise SystemExit(f"{database.name} failed quick_check: {check}")
PY

snapshot=snap-$(date -u +%Y%m%dT%H%M%S.%NZ)
mv "$new" "$root/$snapshot"
trap - EXIT
ln -s "$snapshot" "$root/.trackio.tmp"
mv -T "$root/.trackio.tmp" "$root/trackio"  # rename(2): readers see the old or the new snapshot
find "$root" -mindepth 1 -maxdepth 1 -name 'snap-*' | sort | head -n -2 | xargs -r rm -rf

echo "snapshot: $root/trackio -> $snapshot ($(cd "$root/trackio" && stat -c '%n %s bytes' -- *.db | paste -sd,))"
echo "view:     TRACKIO_DIR=$root/trackio trackio show --project $project"
if [[ "${1:-}" == --check ]]; then
    shift
    "$python" "$here/check_trackio.py" "$root/trackio" --project "$project" "$@"
fi
