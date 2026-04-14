#!/usr/bin/env bash
# Build both CUDA clustering programs.
# Usage: ./build.sh [kmeans|meanshift|all]
set -euo pipefail

TARGET="${1:-all}"
ROOT="$(cd "$(dirname "$0")" && pwd)"

build_one() {
    local dir="$1"
    echo "==> Building $dir"
    make -C "$ROOT/$dir" clean
    make -C "$ROOT/$dir"
}

case "$TARGET" in
    kmeans)    build_one kmeans ;;
    meanshift) build_one meanshift ;;
    all)       build_one kmeans; build_one meanshift ;;
    *)
        echo "Usage: $0 [kmeans|meanshift|all]" >&2
        exit 1
        ;;
esac

echo "Done."
