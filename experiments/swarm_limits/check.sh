#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -f "$work/Space.olean" "$work/Space.olean.private" "$work/Space.olean.server" "$work/Space.ilean" "$work/Space.ir" "$work/Space.olean.hash" "$work/audit"; rmdir "$work"' EXIT
export LEAN_PATH="$work"
lean +leanprover/lean4:v4.33.1 -R experiments/swarm_space -o "$work/Space.olean" experiments/swarm_space/Space.lean
lean +leanprover/lean4:v4.33.1 experiments/swarm_limits/Dominance.lean > "$work/audit" || { cat "$work/audit"; exit 1; }
cat "$work/audit"
! grep -q 'sorryAx' "$work/audit"
