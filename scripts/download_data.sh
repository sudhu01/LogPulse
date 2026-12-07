#!/usr/bin/env bash
# Download and extract the Loghub BGL and OpenStack datasets into data/raw/.
# Source: Loghub full datasets on Zenodo, record 8196385.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/data/raw"
BASE="https://zenodo.org/records/8196385/files"

mkdir -p "$RAW/_archives" "$RAW/bgl" "$RAW/openstack"

fetch() {  # name expected_md5
  local name="$1" md5="$2" path="$RAW/_archives/$1"
  if [[ ! -f "$path" ]]; then
    echo "Downloading $name"
    curl -sSL --fail -o "$path" "$BASE/$name?download=1"
  fi
  echo "$md5  $path" | md5sum -c -
}

fetch BGL.zip          4452953c470f2d95fcb32d5f6e733f7a
fetch OpenStack.tar.gz 66bd42c07837a094d9b0ea2d036b5713

unzip -oq "$RAW/_archives/BGL.zip" -d "$RAW/bgl"
tar -xzf "$RAW/_archives/OpenStack.tar.gz" -C "$RAW/openstack"

# Loghub 2k samples: hand-labelled templates, used to check the parser (PLAN.md D1.2).
mkdir -p "$RAW/samples"
for ds in BGL OpenStack; do
  for suffix in 2k.log 2k.log_structured.csv 2k.log_templates.csv; do
    out="$RAW/samples/${ds}_$suffix"
    [[ -s "$out" ]] && continue
    echo "Downloading ${ds}_$suffix"
    curl -sSL --fail --retry 4 --retry-all-errors -o "$out" \
      "https://raw.githubusercontent.com/logpai/loghub/master/$ds/${ds}_$suffix" ||
      curl -sSL --fail --retry 3 -o "$out" \
        "https://cdn.jsdelivr.net/gh/logpai/loghub@master/$ds/${ds}_$suffix"
  done
done

echo "Done:"
wc -l "$RAW/bgl/BGL.log" "$RAW"/openstack/*.log
