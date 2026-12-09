#!/usr/bin/env bash
# Watch a RunPod pod from CLAIX (#29). Prints one line per event, so it works both in a terminal
# and as an agent's background monitor (each stdout line becomes one notification).
#
#   cloud/watch_pod.sh status <pod-id> [max-minutes]   pod state on change, every 30 s; exits when
#                                                      the pod is gone (and prints the account's
#                                                      spend/hr) or after max-minutes (default 75)
#   cloud/watch_pod.sh logs <pod-id> [steps]           follow container output and start/stop/error
#                                                      system events; image-pull progress, repeated
#                                                      "still fetching" lines and lerobot-train step
#                                                      lines are dropped (kept with "steps");
#                                                      token-like strings are masked
#
# Uses runpodctl with the key saved by `runpodctl doctor` (cloud/README.md). Read-only: it never
# changes or deletes a pod.
set -uo pipefail

mode=${1:-}; pod=${2:-}
[[ -n $mode && -n $pod ]] || { sed -n '5,13p' "$0"; exit 2; }

case $mode in
status)
    end=$((SECONDS + 60 * ${3:-75})); prev=""
    while (( SECONDS < end )); do
        out=$(runpodctl pod get "$pod" 2>&1)
        if grep -q '"not_found"' <<<"$out"; then
            spend=$(runpodctl me 2>/dev/null | python3 -c 'import sys,json; print(json.load(sys.stdin).get("currentSpendPerHr"))' 2>/dev/null)
            echo "$(date -u +%H:%M:%S) pod $pod gone; account spend/hr now: ${spend:-?}"
            exit 0
        fi
        cur=$(python3 -c 'import sys,json
try:
    d = json.loads(sys.stdin.read())
    print(d.get("desiredStatus"), "| $/h", d.get("costPerHr"))
except Exception as e:
    print("unreadable reply:", str(e)[:80])' <<<"$out")
        [[ $cur != "$prev" ]] && echo "$(date -u +%H:%M:%S) $cur" && prev=$cur
        sleep 30
    done
    echo "$(date -u +%H:%M:%S) TIMEOUT: pod $pod still exists after ${3:-75} min; check it and delete with: runpodctl pod delete $pod"
    exit 1
    ;;
logs)
    runpodctl pod logs "$pod" --follow 2>&1 | KEEP_STEPS=${3:-} python3 -u -c '
import json, os, re, sys
keep_steps = os.environ.get("KEEP_STEPS") == "steps"
skip = re.compile(r"Downloading|Extracting|Waiting|Verifying|Pulling fs layer|Download complete|"
                  r"Pull complete|Already exists|still fetching image|^create container \S+$")
secret = re.compile(r"(hf_|rpa_)[A-Za-z0-9]{8,}")
for raw in sys.stdin:
    try:
        d = json.loads(raw)
    except ValueError:
        print("raw:", secret.sub(r"\1<redacted>", raw.strip())[:200], flush=True)
        continue
    src, line = d.get("source"), d.get("line", "")
    if (src == "system" and skip.search(line)) or (" step:" in line and not keep_steps):
        continue
    ts = d.get("ts", "")[11:19]
    print(ts, src + ":", secret.sub(r"\1<redacted>", line)[:220], flush=True)
'
    ;;
*)
    sed -n '5,12p' "$0"; exit 2
    ;;
esac
