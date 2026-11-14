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

Upworthy Research Archive, exploratory dataset (Matias et al., 2021),
CC BY 4.0, from https://osf.io/jd64p/. Not included in this repo; download it
into `data/raw/`. File name, download date and checksum: to be added.