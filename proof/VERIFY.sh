#!/usr/bin/env bash
# Verify the provenance record of this repository.
#
#   bash proof/VERIFY.sh
#
#   1. every file matches proof/MANIFEST_oss.sha256, and no file is missing from the manifest;
#   2. the DigiCert and Sectigo RFC 3161 timestamps are valid signatures over that manifest;
#   3. the two timestamps in prereg/ are valid signatures over the hash of the Round-2 protocol.
#
# Works on Linux, macOS and Git Bash for Windows. Needs bash, openssl and sha256sum (or shasum).
# If no CA bundle is found automatically, set CAFILE=/path/to/ca-bundle.crt.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=MANIFEST_oss
PROTOCOL_SHA256=943446361da2af16846e9c2aba72cd3e75ecf80941e556dc05487368e6a5dbbf

if command -v sha256sum >/dev/null 2>&1; then SHA="sha256sum"
elif command -v shasum >/dev/null 2>&1; then SHA="shasum -a 256"
else echo "need sha256sum or shasum"; exit 1; fi

find_ca() {
  local d f
  d="$(openssl version -d 2>/dev/null | sed -e 's/^OPENSSLDIR: "//' -e 's/"$//')"
  for f in "${CAFILE:-}" "${SSL_CERT_FILE:-}" \
           /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/ca-bundle.pem \
           /etc/ssl/cert.pem /opt/homebrew/etc/openssl@3/cert.pem /usr/local/etc/openssl@3/cert.pem \
           /mingw64/etc/ssl/certs/ca-bundle.crt /usr/ssl/certs/ca-bundle.crt /mingw64/ssl/certs/ca-bundle.crt \
           "$d/cert.pem" "$d/certs/ca-bundle.crt" "$d/certs/ca-certificates.crt"; do
    if [ -n "$f" ] && [ -f "$f" ]; then echo "$f"; return 0; fi
  done
  return 1
}
# The files of a release: everything except git metadata, the working files that .gitignore
# excludes (runs/, preds/, results/, data/, .venv/, Python caches) and the manifest with its
# timestamp files, which cannot contain themselves.
list_files() {
  find . -type f ! -path './.git/*' ! -path './runs/*' ! -path './preds/*' ! -path './results/*' ! -path './data/*' ! -path './.venv/*' \
       ! -path '*/__pycache__/*' ! -name '*.pyc' \
       ! -name "$NAME.sha256" ! -name "$NAME.tsq" ! -name "${NAME}_digicert.tsr" ! -name "${NAME}_sectigo.tsr" \
    | sed 's#^\./##' | LC_ALL=C sort
}

CA="$(find_ca)" || { echo "no CA bundle found; set CAFILE=/path/to/ca-bundle.crt"; exit 1; }

echo "== 1. files against proof/$NAME.sha256"
OUT="$($SHA -c "proof/$NAME.sha256" 2>&1)" || { echo "$OUT" | grep -v ': OK$' || true; echo "MANIFEST CHECK FAILED"; exit 1; }
echo "   $(echo "$OUT" | grep -c ': OK$') files match"
LISTED="$(sed 's/^[0-9a-f]\{64\}  //' "proof/$NAME.sha256" | LC_ALL=C sort)"
PRESENT="$(list_files)"
if [ "$LISTED" != "$PRESENT" ]; then
  echo "   files present but not listed, or listed but not present:"
  diff <(echo "$LISTED") <(echo "$PRESENT") | grep '^[<>]' || true
  echo "MANIFEST COVERAGE FAILED"; exit 1
fi
echo "   every file of the repository is listed"

echo "== 2. RFC 3161 timestamps of the manifest"
for tsa in digicert sectigo; do
  openssl ts -verify -data "proof/$NAME.sha256" -in "proof/${NAME}_${tsa}.tsr" -CAfile "$CA" >/dev/null 2>&1 \
    || { echo "   $tsa: VERIFICATION FAILED"; exit 1; }
  echo "   $tsa: OK, $(openssl ts -reply -in "proof/${NAME}_${tsa}.tsr" -text 2>/dev/null | grep 'Time stamp:')"
done

echo "== 3. RFC 3161 timestamps of the Round-2 protocol (hash $PROTOCOL_SHA256)"
for tsa in digicert sectigo; do
  openssl ts -verify -digest "$PROTOCOL_SHA256" -in "prereg/PROTOCOL_R2_${tsa}.tsr" -CAfile "$CA" >/dev/null 2>&1 \
    || { echo "   $tsa: VERIFICATION FAILED"; exit 1; }
  echo "   $tsa: OK, $(openssl ts -reply -in "prereg/PROTOCOL_R2_${tsa}.tsr" -text 2>/dev/null | grep 'Time stamp:')"
done

echo "ALL CHECKS PASSED"
