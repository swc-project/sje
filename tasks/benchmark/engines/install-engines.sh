#!/usr/bin/env bash
# Downloads the engines that compare.py compares with SJE, and writes
# <dir>/engines.json for `compare.py --engines`.
#
# Usage: install-engines.sh <dir>
#
# The script supports only Linux x86_64: some engines have no release
# binaries for other platforms. It checks the SHA-256 digest of each download.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <dir>" >&2
  exit 1
fi
if [[ "$(uname -s)-$(uname -m)" != "Linux-x86_64" ]]; then
  echo "error: only Linux x86_64 is supported" >&2
  exit 1
fi

QUICKJS_NG_VERSION=v0.18.0
QUICKJS_NG_SHA256=85ded23b9fabe8c1644fc40a8d2bbdd71157affcbd807359c618cc717ee24d7d
HERMES_VERSION=v0.13.0
HERMES_SHA256=aead6eb0b8f563bb022354352eae32dad96c933330b6c1941b6db17674ca68ae
BOA_VERSION=v0.22
BOA_SHA256=d3484a63c9ee5f025de11379d055285a0bc015cf6d1d45b895e0d0f93566d671
V8_VERSION=16.2.67
V8_SHA256=48e492ef4c3f5f58e16776c7b3a81b07d244ed1f078c02dfaaf9f2e8c70c808a

dir="$1"
mkdir -p "$dir"
dir="$(cd "$dir" && pwd)"

# download <url> <sha256> <output>
download() {
  curl --fail --silent --show-error --location --retry 3 --output "$3" "$1"
  echo "$2  $3" | sha256sum --check --quiet
}

download "https://github.com/quickjs-ng/quickjs/releases/download/$QUICKJS_NG_VERSION/qjs-linux-x86_64" \
  "$QUICKJS_NG_SHA256" "$dir/qjs"
chmod +x "$dir/qjs"

download "https://github.com/facebook/hermes/releases/download/$HERMES_VERSION/hermes-cli-linux.tar.gz" \
  "$HERMES_SHA256" "$dir/hermes.tar.gz"
mkdir -p "$dir/hermes"
tar -xzf "$dir/hermes.tar.gz" -C "$dir/hermes"
rm "$dir/hermes.tar.gz"

download "https://github.com/boa-dev/boa/releases/download/$BOA_VERSION/boa-x86_64-unknown-linux-gnu" \
  "$BOA_SHA256" "$dir/boa"
chmod +x "$dir/boa"

download "https://storage.googleapis.com/chromium-v8/official/canary/v8-linux64-rel-$V8_VERSION.zip" \
  "$V8_SHA256" "$dir/v8.zip"
mkdir -p "$dir/v8"
unzip -q -o "$dir/v8.zip" -d "$dir/v8"
rm "$dir/v8.zip"
chmod +x "$dir/v8/d8"

cat > "$dir/engines.json" <<EOF
{
  "quickjs-ng": {"version": "$QUICKJS_NG_VERSION", "qjs": "$dir/qjs"},
  "hermes": {"version": "$HERMES_VERSION", "hermes": "$dir/hermes/hermes", "hermesc": "$dir/hermes/hermesc", "hvm": "$dir/hermes/hvm"},
  "boa": {"version": "$BOA_VERSION", "boa": "$dir/boa"},
  "v8": {"version": "$V8_VERSION", "d8": "$dir/v8/d8", "files": ["$dir/v8/snapshot_blob.bin", "$dir/v8/icudtl.dat"]}
}
EOF
echo "Installed the engines in $dir"
