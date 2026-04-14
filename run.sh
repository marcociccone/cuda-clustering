#!/usr/bin/env bash
# Run either the kmeans or meanshift program against one of the sample inputs.
#
# Usage:
#   ./run.sh kmeans    <firenze|lucca> [numClusters]
#   ./run.sh meanshift <firenze|lucca> [bandwidth]
#
# Set NO_GL=1 to skip the GLUT window (useful for headless machines / CI).
set -euo pipefail

PROG="${1:-}"
DATASET="${2:-firenze}"
PARAM="${3:-}"

ROOT="$(cd "$(dirname "$0")" && pwd)"

case "$DATASET" in
    firenze|lucca) ;;
    *) echo "Unknown dataset: $DATASET (expected firenze or lucca)" >&2; exit 1 ;;
esac

case "$PROG" in
    kmeans)
        PARAM="${PARAM:-68}"
        cd "$ROOT/kmeans"
        [[ -x ./kmeans ]] || make
        ./kmeans "$DATASET.gps" "$PARAM"
        ;;
    meanshift)
        PARAM="${PARAM:-0.003}"
        cd "$ROOT/meanshift"
        [[ -x ./meanshift ]] || make
        ./meanshift "$DATASET.gps" "$PARAM"
        ;;
    *)
        echo "Usage:" >&2
        echo "  $0 kmeans    <firenze|lucca> [numClusters]" >&2
        echo "  $0 meanshift <firenze|lucca> [bandwidth]" >&2
        exit 1
        ;;
esac
