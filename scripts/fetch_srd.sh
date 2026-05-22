#!/usr/bin/env bash
# Download and unzip the d20 SRD into ./data/srd_html/ (idempotent).
#
# Override the source URL with SRD_URL=... and the destination with the
# first positional argument.

set -euo pipefail

SRD_URL="${SRD_URL:-http://dndsrd.net/sovelior_sage_srd.zip}"
DEST="${1:-data/srd_html}"

if [[ -d "$DEST" ]] && [[ -n "$(ls -A "$DEST" 2>/dev/null)" ]]; then
    echo "$DEST already exists and is non-empty; nothing to do."
    exit 0
fi

mkdir -p "$DEST"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "downloading $SRD_URL ..."
curl -fSL --progress-bar -o "$TMP/srd.zip" "$SRD_URL"

echo "extracting to $DEST ..."
unzip -q "$TMP/srd.zip" -d "$DEST"

count="$(find "$DEST" -maxdepth 2 -name '*.html' -type f | wc -l)"
echo "done: $count HTML files in $DEST"
