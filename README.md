# Upworthy Experiment Audit

How many of Upworthy's A/B-test "winners" were real? An audit of about 4,800
headline experiments (2013–2015) using multiple-testing correction, a
winner's-curse check, and a power audit, plus a simulated comparison of
testing protocols.

**Status:** in progress. The analysis plan in [ANALYSIS_PLAN.md](ANALYSIS_PLAN.md)
was committed before the data was downloaded.

## Setup

Requires Python 3.13.5.

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
```

`requirements.txt` lists the six direct dependencies. Install from the lock
file, which pins everything; installing from `requirements.txt` alone can pull
a pre-release of `wrapt`.

## Data

Upworthy Research Archive, exploratory dataset (Matias et al., 2021; author
correction 2024), CC BY 4.0, from https://osf.io/jd64p/. Not included in this
repo; download it into `data/raw/`.

| | |
| --- | --- |
| File | `upworthy-archive-exploratory-packages-03.12.2020.csv` (OSF Storage, `upworthy-archive-datasets/`) |
| Downloaded | 2026-11-13 |
| SHA-256 | `8368313b060f4015a0c6fb34e6d788163cee29554144aba9390b14922eb9d8ce` |
| Contents | 22,666 packages from 4,873 tests; 17 columns |

This version of the file has no randomization-flag column. Following the
maintainers' 2024 correction, tests created from 2013-06-25 through the end of
2014-01-10 are treated as not randomized and excluded (see ANALYSIS_PLAN.md,
Phase 1).

To verify your copy: `shasum -a 256 data/raw/upworthy-archive-exploratory-packages-03.12.2020.csv`
