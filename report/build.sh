#!/usr/bin/env bash
# Compile main.tex into main.pdf. Auxiliary files go to a temporary sub-directory that is removed at the
# end, so the source directory holds only main.pdf and main.log afterwards.
#
#   bash build.sh
#
# Needs pdflatex with the packages listed at the top of main.tex (a TinyTeX or TeX Live installation).
# Where the kernel allows it, the TeX tree is bind-mounted at /tmp/texlive inside a private mount
# namespace, so that main.log shows a neutral path instead of the location of the local TeX installation.
set -euo pipefail
cd "$(dirname "$0")"

PDFLATEX="$(command -v pdflatex || true)"
if [ -z "$PDFLATEX" ] && [ -x "$HOME/.TinyTeX/bin/x86_64-linux/pdflatex" ]; then
  PDFLATEX="$HOME/.TinyTeX/bin/x86_64-linux/pdflatex"
fi
[ -n "$PDFLATEX" ] || { echo "pdflatex not found"; exit 1; }
REAL="$(readlink -f "$PDFLATEX")"
ARCHDIR="$(dirname "$REAL")"                 # .../bin/<arch>
TEXROOT="$(cd "$ARCHDIR/../.." && pwd)"      # root of the TeX tree
ARCH="$(basename "$ARCHDIR")"

compile='
set -euo pipefail
rm -rf .build && mkdir .build
for pass in 1 2 3; do
  "$1" -interaction=nonstopmode -halt-on-error -output-directory=.build main.tex >/dev/null \
    || { tail -n 40 .build/main.log; rm -rf .build; exit 1; }
done
cp .build/main.pdf .build/main.log .
rm -rf .build
'

MP=/tmp/texlive
if command -v unshare >/dev/null 2>&1 && unshare --user --map-root-user --mount true 2>/dev/null && mkdir -p "$MP" 2>/dev/null; then
  unshare --user --map-root-user --mount bash -c 'mount --bind "$1" "$2" && bash -c "$3" _ "$2/bin/$4/pdflatex"' _ "$TEXROOT" "$MP" "$compile" "$ARCH"
  rmdir "$MP" 2>/dev/null || true
else
  bash -c "$compile" _ "$PDFLATEX"
  echo "note: compiled without a private mount; main.log records the path of the local TeX installation"
fi

echo "--- warnings in main.log (empty means none):"
grep -n -E "undefined|multiply defined|Missing character|Overfull|Underfull .hbox|LaTeX Warning|Package .* Warning" main.log || true
grep -E "^Output written" main.log
