#!/usr/bin/env bash
# Rebuild proof/MANIFEST_oss.sha256 and obtain fresh RFC 3161 timestamps for it.
#
#   bash proof/MAKE_PROOF.sh
#
# Run it after the last edit of the repository (for example after filling in the placeholders) and before
# tagging a release: a timestamp is valid only for the exact files it was taken over.
# Only the timestamp query, which contains the SHA-256 of the manifest and nothing else, is sent to the
# two timestamp services (DigiCert and Sectigo).
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=MANIFEST_oss

if command -v sha256sum >/dev/null 2>&1; then SHA="sha256sum"
elif command -v shasum >/dev/null 2>&1; then SHA="shasum -a 256"
else echo "need sha256sum or shasum"; exit 1; fi

# The files of a release: everything except git metadata, the working files that .gitignore
# excludes (runs/, preds/, results/, data/, .venv/, Python caches) and the manifest with its
# timestamp files, which cannot contain themselves.
list_files() {
  find . -type f ! -path './.git/*' ! -path './runs/*' ! -path './preds/*' ! -path './results/*' ! -path './data/*' ! -path './.venv/*' \
       ! -path '*/__pycache__/*' ! -name '*.pyc' \
       ! -name "$NAME.sha256" ! -name "$NAME.tsq" ! -name "${NAME}_digicert.tsr" ! -name "${NAME}_sectigo.tsr" \
    | sed 's#^\./##' | LC_ALL=C sort
}

# one line per file: "<sha256>  <path>", paths relative to this directory, sorted bytewise.
list_files | tr '\n' '\0' | xargs -0 $SHA \
  | sed 's/^\([0-9a-f]\{64\}\) [ *]/\1  /' > "proof/$NAME.sha256"
echo "manifest: $(wc -l < "proof/$NAME.sha256" | tr -d ' ') files, sha256 $($SHA "proof/$NAME.sha256" | cut -c1-64)"

openssl ts -query -data "proof/$NAME.sha256" -sha256 -cert -no_nonce -out "proof/$NAME.tsq"
curl -sS --fail -H 'Content-Type: application/timestamp-query' --data-binary "@proof/$NAME.tsq" \
     http://timestamp.digicert.com -o "proof/${NAME}_digicert.tsr"
sleep 16     # Sectigo asks automated clients to leave at least 15 seconds between requests
curl -sS --fail -H 'Content-Type: application/timestamp-query' --data-binary "@proof/$NAME.tsq" \
     http://timestamp.sectigo.com -o "proof/${NAME}_sectigo.tsr"

bash proof/VERIFY.sh
