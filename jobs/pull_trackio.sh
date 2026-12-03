#!/usr/bin/env bash
# Pull the latest Trackio snapshot of a RunPod ACT sweep or DP run from the private HF Bucket (#17) and
# swap it in atomically for a local dashboard. Login node, Hub read only; repeat to refresh.
#   jobs/pull_trackio.sh <pod id> [--check [--json]]
# The local copy is $TRACKIO_LIVE_ROOT/<pod id>/trackio, a symlink to the newest snapshot; the
# previous snapshot is kept for a dashboard that is still reading it. --check runs
# jobs/check_trackio.py on the new snapshot. Set FIL_TRACKIO_PROJECT=franka-square-dp for a DP pod.
set -euo pipefail

pod=${1:?usage: jobs/pull_trackio.sh <pod id> [--check [--json]]}
shift
bucket=${FIL_TRACKIO_BUCKET:-Hsiang-Lin/fil-square-act-trackio-bucket}
project=${FIL_TRACKIO_PROJECT:-franka-square-act}
root=${TRACKIO_LIVE_ROOT:-$HPCWORK/franka-il/runs/trackio_live}/$pod
python=${FIL_TOOLS_PYTHON:-$HOME/.local/share/franka-hf-tools/bin/python}
here=$(cd "$(dirname "$0")" && pwd)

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
