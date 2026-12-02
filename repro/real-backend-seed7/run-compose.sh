#!/bin/bash
# Always stop serving when the foreground reproduction command exits.
set -euo pipefail
cd "$(dirname "$0")/../.."
compose=(docker compose -f repro/real-backend-seed7/compose.yaml)
trap '"${compose[@]}" down' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"${compose[@]}" build backend
"${compose[@]}" up -d --wait backend
"${compose[@]}" run --rm runner "${@:-evaluate}"
