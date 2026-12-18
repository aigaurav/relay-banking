#!/usr/bin/env bash
set -euo pipefail
test -f .env
grep -Eq '^RELAY_DOMAIN=.+$' .env
previous=$(cat current-image 2>/dev/null || true)
deploy() {
  RELAY_IMAGE="$1" docker compose --profile cloud up --no-build -d --wait --wait-timeout 180
}
if deploy "${1:?Provide the tested image tag}"; then
  printf '%s\n' "$1" > current-image
else
  if [[ -n "$previous" ]]; then deploy "$previous"; fi
  exit 1
fi
