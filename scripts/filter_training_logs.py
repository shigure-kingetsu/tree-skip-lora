#!/usr/bin/env python3
"""
Deterministic filter that turns raw training logs into the compact, pure-LF,
ASCII-only logs shipped under artifacts/*/logs/.

Why the raw logs are not shipped verbatim:
  * they are full of carriage-return progress-bar updates (tqdm), which break
    the repository's "LF only" rule and bury the informative lines;
  * one raw log (legal_rework/logs/ablations.log) continues, after the Tree4
    legal ablation, with the training output of the non-public Chinese case
    study, which contains source text that must not be published.

What the filter does (and nothing else):
  1. decodes as UTF-8 and splits on both "\r" and "\n";
  2. drops progress-bar fragments (any piece containing "%|") and empty pieces;
  3. strips trailing whitespace;
  4. for a log listed in CUT_BEFORE, stops at the first line starting with the
     given marker and appends one explanatory line;
  5. refuses to write a file that still contains a non-ASCII character.

Every informative line (stage headers, "[train]" lines with row counts and
truncation counts, loss lines, "Saved ... in <seconds>s", "[eval]" lines, gate
reports, scorer outputs, start/end timestamps) is kept verbatim.

The SHA-256 of each raw input log and of each filtered output is written to
artifacts/LOGS_PROVENANCE.json so the mapping can be re-checked by anyone who
holds the raw logs.

usage: filter_training_logs.py <raw_root> <artifacts_dir>
"""
import hashlib
import json
import os
import sys

# raw log (relative to raw_root) -> shipped log (relative to artifacts_dir)
LOGS = [
    ("legal_rework/logs/modA.log", "legal_rework/logs/modA.log"),
    ("legal_rework/logs/modB.log", "legal_rework/logs/modB.log"),
    ("legal_rework/logs/ablations.log", "legal_rework/logs/ablations_tree4_only.log"),
    ("clinc_rework/logs/clinc.log", "clinc_rework/logs/clinc.log"),
    ("clinc_closed/logs/closed_s1s2.log", "clinc_closed/logs/closed_s1s2.log"),
    ("debug_rework_v1/logs/debug25.log", "debug_rework_v1/logs/debug25.log"),
    ("debug_clean16/logs/probes.log", "debug_clean16/logs/probes.log"),
    ("debug_static12/logs/static12.log", "debug_static12/logs/static12.log"),
    ("rework_r2/autochain.log", "rework_r2/autochain.log"),
    ("rework_r2/clinc/logs/r2_clinc.log", "rework_r2/clinc/logs/r2_clinc.log"),
    ("rework_r2/legal/logs/r2_legal.log", "rework_r2/legal/logs/r2_legal.log"),
]

# raw log -> line prefix at which the shipped copy stops (that line is NOT kept)
CUT_BEFORE = {
    "legal_rework/logs/ablations.log": "=== [Chinese ",
}
CUT_NOTE = ("[filtered] remainder of this log withheld: it is the training output of the "
            "non-public Chinese case study and contains source text.")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def filter_log(raw_bytes, cut_prefix=None):
    text = raw_bytes.decode("utf-8", errors="replace")
    out = []
    cut = False
    for piece in text.replace("\r", "\n").split("\n"):
        line = piece.rstrip()
        if not line:
            continue
        if cut_prefix and line.startswith(cut_prefix):
            out.append(CUT_NOTE)
            cut = True
            break
        if "%|" in line:          # tqdm progress-bar fragment
            continue
        out.append(line)
    body = "\n".join(out) + "\n"
    bad = sorted({ch for ch in body if ord(ch) > 127})
    if bad:
        raise SystemExit(f"non-ASCII characters survived the filter: {bad[:20]!r}")
    return body.encode("ascii"), len(out), cut


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    raw_root, art = sys.argv[1], sys.argv[2]
    prov = {"filter": "scripts/filter_training_logs.py", "logs": []}
    for src, dst in LOGS:
        raw = open(os.path.join(raw_root, src), "rb").read()
        body, n_lines, cut = filter_log(raw, CUT_BEFORE.get(src))
        out_path = os.path.join(art, dst)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(body)
        prov["logs"].append({
            "raw_log": src,
            "raw_sha256": sha256_bytes(raw),
            "raw_bytes": len(raw),
            "shipped_log": dst,
            "shipped_sha256": sha256_bytes(body),
            "shipped_lines": n_lines,
            "truncated_before_non_public_section": cut,
        })
        print(f"{src} ({len(raw)} bytes) -> {dst} ({n_lines} lines){' [cut]' if cut else ''}")
    with open(os.path.join(art, "LOGS_PROVENANCE.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(prov, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
