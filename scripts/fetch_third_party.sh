#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${ROOT_DIR}/third_party/manifest.json"
TARGET_DIR="${ROOT_DIR}/external"
INCLUDE_OPTIONAL=0

usage() {
  cat <<'EOF'
Usage: ./scripts/fetch_third_party.sh [--include-optional]

Clone or update pinned third-party implementations into ignored external/.
EOF
}

for arg in "$@"; do
  case "${arg}" in
    --include-optional)
      INCLUDE_OPTIONAL=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: ${arg}" >&2
      usage >&2
      exit 2
      ;;
  esac
done

mkdir -p "${TARGET_DIR}"

while IFS=$'\t' read -r name url commit default_clone patch_names; do
  if [[ "${default_clone}" != "true" && "${INCLUDE_OPTIONAL}" -ne 1 ]]; then
    echo "Skipping optional repository ${name}"
    continue
  fi

  dest="${TARGET_DIR}/${name}"
  if [[ ! -d "${dest}/.git" ]]; then
    echo "Cloning ${name} -> ${dest}"
    git clone "${url}" "${dest}"
  else
    echo "Updating ${name} in ${dest}"
  fi

  git -C "${dest}" fetch origin "${commit}" --depth 1 2>/dev/null || git -C "${dest}" fetch origin
  git -C "${dest}" checkout --detach "${commit}"

  actual="$(git -C "${dest}" rev-parse HEAD)"
  if [[ "${actual}" != "${commit}" ]]; then
    echo "Pinned checkout mismatch for ${name}: expected ${commit}, got ${actual}" >&2
    exit 1
  fi

  if [[ -n "${patch_names}" ]]; then
    read -r -a patches <<< "${patch_names}"
    for index in "${!patches[@]}"; do
      patches[index]="${ROOT_DIR}/${patches[index]}"
    done
    if git -C "${dest}" apply --check "${patches[@]}" 2>/dev/null; then
      git -C "${dest}" apply "${patches[@]}"
    elif git -C "${dest}" apply --reverse --check "${patches[@]}" 2>/dev/null; then
      echo "Patches already applied for ${name}"
    else
      echo "Patches do not apply cleanly for ${name}" >&2
      exit 1
    fi
  fi
done < <(
  python3 - "${MANIFEST}" <<'PY'
import json
import sys

manifest = json.load(open(sys.argv[1], encoding="utf-8"))
for repo in manifest["repositories"]:
    print(
        repo["name"],
        repo["url"],
        repo["commit"],
        str(repo.get("default_clone", True)).lower(),
        " ".join(repo.get("patches", [])),
        sep="\t",
    )
PY
)

echo "Third-party repositories are pinned under ${TARGET_DIR}"
