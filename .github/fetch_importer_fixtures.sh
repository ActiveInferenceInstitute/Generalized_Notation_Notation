#!/usr/bin/env bash
# Only for shallow CI checkouts. Tests use the annotated refs to archive src/gnn.
set -euo pipefail

git fetch --atomic --no-tags --depth=1 origin \
  refs/tags/v5.0.3:refs/tags/v5.0.3 \
  refs/tags/v5.1.0:refs/tags/v5.1.0

verify_tag() {
  local actual
  actual=$(git --no-replace-objects rev-parse --verify "refs/tags/$1^{tag}")
  if [[ "$actual" != "$2" ]]; then
    printf 'Unexpected importer fixture %s, expected tag %s, got %s\n' "$1" "$2" "$actual" >&2
    exit 1
  fi
}

# The independently pinned manifests retain their pre-rewrite commit IDs.
verify_tag v5.0.3 abf42e21ee3febe3cd4916c0fb9275cd3d554c82
verify_tag v5.1.0 d624d643274151ae29eb4f381361f48c882dbc38
