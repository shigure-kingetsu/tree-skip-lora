# Technical report

`main.pdf` is the technical report of this repository; `main.tex` is its source. Every table in it is read at
compile time from `../tables/`, which `scripts/make_all_tables.py` generates; no table is typed by hand.

| File | What it is |
|:---|:---|
| `main.tex` | The report. Plain ASCII LaTeX. |
| `main.pdf`, `main.log` | The compiled report and the log of the last compilation. |
| `build.sh` | Compiles `main.tex` three times and leaves only `main.pdf` and `main.log` behind. |

## Rebuild

```bash
python scripts/make_all_tables.py        # from the repository root, only if the inputs changed
bash report/build.sh                     # needs pdflatex (TinyTeX or TeX Live)
python scripts/check_docs.py             # every result number in the documents and the report is in the tables
```

The PDF carries no creation date and no random identifier, so the same sources and the same TeX
distribution give the same file.

## Metadata

Author, repository address, release tag and text licence are defined once near the top of `main.tex`
(`\authorname`, `\repourl`, `\releasetag`, `\reportlicence`). After any edit, run `bash report/build.sh`
and then `bash proof/MAKE_PROOF.sh` from the repository root: a timestamp is valid only for the exact files
it was taken over.

## Licence

The text of this report (`main.tex`, `main.pdf`) is licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). The MIT licence of the code does not cover it.
