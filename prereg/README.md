# Pre-registered Round-2 protocol

(The ten timestamped plans of Round 3 are in [`../r3/prereg/`](../r3/prereg/), listed in
[`../r3/README.md`](../r3/README.md).)

`PROTOCOL_R2_redacted.md` is the experimental protocol of Round 2 (experiments R2-1, R2-2, R2-3). It fixed
the arms, data construction, seeds, primary metrics, statistical tests and verdict rules, and it was
timestamped before any Round-2 result existed. The section "When the Round-2 runs were launched" below says
what the logs show about the first Round-2 process, whose launch time was not recorded.

## What is in this directory

| File | Content |
|:---|:---|
| `PROTOCOL_R2_redacted.md` | The protocol text. It differs from the timestamped original in exactly one respect: a directory name of the author's workstation, which occurs twice in hard rule 1, is replaced by `<RESULTS_DIR>/`. |
| `PROTOCOL_R2.sha256` | SHA-256 of the timestamped original: `943446361da2af16846e9c2aba72cd3e75ecf80941e556dc05487368e6a5dbbf`. |
| `PROTOCOL_R2.tsq` | The RFC 3161 timestamp query (it contains that hash and nothing else). |
| `PROTOCOL_R2_digicert.tsr` | DigiCert timestamp token, 2026-12-11 17:03:36 UTC. |
| `PROTOCOL_R2_sectigo.tsr` | Sectigo timestamp token, 2026-12-11 17:03:38 UTC. |

## When the Round-2 runs were launched

- The two tokens are dated 17:03:36 and 17:03:38 UTC on 2026-12-11.
- The launch time of the first Round-2 process (CLINC150 R2-3: Flat and Tree on subset s0, then TreeOOS625
  on s0-s2) was not logged. `artifacts/rework_r2/autochain.log` records that it ended at 21:50:13 UTC, and
  `artifacts/rework_r2/clinc/logs/r2_clinc.log` holds 16,703 s of logged training and evaluation for it, so
  it was launched no later than 17:11:50 UTC. The logged time does not include loading the model before
  each training and evaluation process, so the launch may have preceded the timestamp by a few minutes.
  The logs cannot show which came first.
- The first evaluation pass of that process ended at least 3,573 s after its launch. For any Round-2 result
  to have existed at the time of the timestamp, the process would need more than 68 minutes of unlogged
  time.
- Every other Round-2 process was launched after that one had ended: the remaining CLINC150 subsets at
  21:50 UTC on 2026-12-11 and all legal runs at 01:57 UTC on 2026-12-12.

These figures are computed from the logs by `scripts/make_all_tables.py` (notes of `tables/timeline.md`).

## What can be verified

Anyone can check that both tokens are valid signatures over the hash above:

```bash
openssl ts -verify -digest 943446361da2af16846e9c2aba72cd3e75ecf80941e556dc05487368e6a5dbbf \
    -in prereg/PROTOCOL_R2_digicert.tsr -CAfile /etc/ssl/certs/ca-certificates.crt
openssl ts -verify -digest 943446361da2af16846e9c2aba72cd3e75ecf80941e556dc05487368e6a5dbbf \
    -in prereg/PROTOCOL_R2_sectigo.tsr -CAfile /etc/ssl/certs/ca-certificates.crt
```

(`bash proof/VERIFY.sh` runs both checks and finds the CA bundle on Linux, macOS and Git Bash.)

This proves that a file with that hash existed at that time. Because of the redaction, the hash of the copy
in this directory is different, so the tokens do not by themselves prove that the redacted text is the
original text. The unredacted original is kept by the author and hashes to the value above.

## What the protocol did not cover

The protocol was written after the first-round results had been audited. The Flat and Tree runs on legal
subsets s0-s2 and on legal 100% seed 42 already existed; so did the open-set CLINC150 runs, the DebugBench
runs and the Chinese case study. See "Runs that were started and not finished, and post-hoc settings" in
`CONCLUSIONS.md`.

The protocol asked for Bonferroni lines next to the raw p-values but did not say how tests are grouped into
families. The grouping used in `tables/multiplicity.md` was chosen at analysis time; that table also gives
the line for all twelve primary tests together.

The rules of the protocol are set next to the observed results in `tables/prereg_verdicts.md`.
