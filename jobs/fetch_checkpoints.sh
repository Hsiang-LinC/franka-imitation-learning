#!/usr/bin/env bash
# Download the pinned phase-2 checkpoints (read-only) for offline CLAIX evaluation (#14).
# Only the evaluated weight folder of each entry (pretrained_model or pretrained_model_ema) is
# fetched, at the commit its tag pointed to, into $HPCWORK/franka-il/checkpoints/<name>.
# Run on a login node (needs the network and the private-repo login of `hf auth login`):
#   bash jobs/fetch_checkpoints.sh [MANIFEST] [GROUP]      # GROUP: act, dp, dpabs, pi0abs or all (default)
#   bash jobs/fetch_checkpoints.sh configs/square/phase2_eval_checkpoints_abs.json   # absolute DP (D15)
# Size: pi0 LoRA adapter plus fully trained modules 1.9 GB per step; ACT 206 MB x 15, DP EMA 1.1 GB x 5 (about 8.7 GB); absolute DP EMA about 1.1 GB per tag.
set -euo pipefail
MANIFEST="${1:-configs/square/phase2_eval_checkpoints.json}"
GROUP="${2:-all}"
ROOT="$HPCWORK/franka-il/checkpoints"
python3 - "$MANIFEST" "$GROUP" <<'PY' | while IFS=$'\t' read -r name repo commit folder; do
import json, sys
for c in json.load(open(sys.argv[1]))["checkpoints"]:
    if sys.argv[2] in ("all", c["group"]):
        print(c["name"], c["repo"], c["commit"], c["folder"], sep="\t")
PY
    dest="$ROOT/$name"
    if compgen -G "$dest/$folder/*model.safetensors" >/dev/null && [[ "$(cat "$dest/COMMIT" 2>/dev/null)" == "$commit" ]]; then
        echo "$name: present"; continue
    fi
    hf download "$repo" --revision "$commit" --include "$folder/*" --local-dir "$dest" </dev/null >/dev/null
    echo "$commit" > "$dest/COMMIT"
    echo "$name: $repo@${commit:0:8} $folder"
done
