# Upworthy Experiment Audit

**How many of Upworthy's A/B-test "winners" were real?** An audit of 3,816 headline experiments (2013 to 2015) using multiple-testing correction, a held-out winner's-curse check and a power audit, plus a simulation comparing testing protocols.

**[Interactive dashboard (Tableau Public)](https://public.tableau.com/app/profile/ethan.nguyen1479/viz/UpworthyExperimentAuditHowmanyABtestwinnerswerereal/Upworthyaudit)** · **[One-page memo for a product manager](memo/memo.md)** · **[Pre-registered analysis plan](ANALYSIS_PLAN.md)**

## Key findings

| Finding | Estimate | 95% CI |
| --- | --- | --- |
| Declared winners supported after Benjamini-Hochberg correction | **16.0%** (143 of 895) | 12.1% to 19.4% |
| How much the winning lift was overstated (apparent 41.3% vs. held-out 24.6%) | **40.6%** | 38.6% to 42.4% |
| Tests under 80% power to detect a 20% lift | **99.97%** | 99.92% to 100% |
| Median lift a test could reliably detect | **77.3%** | 76.2% to 78.2% |

CIs are bootstrap intervals from 2,000 resamples of whole tests ([`results/memo_numbers.csv`](results/memo_numbers.csv)).

**Recommendation (from the simulation):** keep the current tests, but only claim a winner when it survives the correction. In simulated stories built from the real tests, that keeps the full 13.4% click gain while cutting winner claims that are not truly better from 25.3% to 0.2%. See the [memo](memo/memo.md) for the trade-offs.

![Declared winners before and after correction](figures/04_winner_counts.png)

## Why this project

A content team running thousands of experiments at once will find "winners" by chance alone. This audit asks how often that happened at Upworthy, how much it inflated the reported lifts, and what testing protocol would have avoided it. The analysis plan was committed to git **before the data was downloaded**, and every change since is logged with a date in its Deviations section.

## Method

| Phase | Script | Question | Main output |
| --- | --- | --- | --- |
| 1 | `01_load_clean.py` | Clean the data; drop tests with broken randomization | `results/cleaning_log.csv` |
| 2 | `02_explore.py` | Test structure, declared winners, sample-ratio checks | `results/tests_design.csv` |
| 3 | `03_per_test_tests.py` | One omnibus p-value per test | `results/tests_pvalues.csv` |
| 4 | `04_fdr_correction.py` | Which effects and declared winners survive BH correction? | `results/fdr_summary.csv` |
| 5 | `05_winners_curse.py` | How much do winning lifts shrink on held-out readers? How much do true effects vary? | `results/winners_curse.csv`, `results/tau2.json` |
| 6 | `06_power_audit.py` | Could the tests detect a realistic effect? | `results/power.csv` |
| 7 | `07_design_and_simulate.py` | Which testing protocol makes fewer unsupported claims at equal traffic? | `results/simulation.csv` |
| 9 | `09_dashboard_data.py` | Tidy data for the Tableau dashboard | `dashboard/data/` |
| 10 | `10_memo_numbers.py` | 95% CIs on the memo's headline numbers | `results/memo_numbers.csv` |

Phase 8 (headline wording) was cut from the plan. A few choices worth knowing:

- **One p-value per test** (chi-square, or Monte Carlo for sparse tables) before any correction, so tests with many versions don't get extra chances.
- **Declared winners** are tested one-sided against the pooled other versions, multiplied by the number of versions (the editor picked 1 of k), then corrected with BH at q = 0.05.
- **Winner's curse** is measured with a held-out split: pick the top version on 80% of each version's readers, measure it on the other 20%, over 20 random seeds.
- **Power** uses a pre-specified 20% lift, never a test's own observed effect (observed power is just a restated p-value).
- **Null twin:** Phases 3 to 5 are rerun on a copy of the data with all real effects removed, and the simulation includes an all-null world. Each must find nothing, and each does.
- **The simulation is labelled as a simulation.** Its designs and effect spread come from the real data.

## Limitations

- The archive holds final totals only, so early stopping ("peeking") can't be detected. If it happened, the current process looks better here than it was.
- Only 895 of 3,816 tests recorded a winner, mostly in early 2013; from 2014 on, 11.9% are supported (CI 7.9% to 17.1%).
- The simulation's inputs are estimated from the same data, and its effect-size estimate is about 7% low.
- 1,057 tests from mid-2013 are excluded because their randomization was broken.

## Repository layout

```
ANALYSIS_PLAN.md   pre-registered plan, with dated Deviations
scripts/           one script per phase, run in order
results/           CSV and JSON outputs (committed)
figures/           PNG figures from each phase
dashboard/         Tableau workbook and its tidy data
memo/              one-page memo for a product manager
data/              raw and processed data (gitignored)
```

## Reproduce

Requires Python 3.13.5.

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
```

Download the data (below) into `data/raw/`, then run the scripts in order:

```
for s in scripts/0*.py scripts/10_memo_numbers.py; do python "$s"; done
```

Every random step uses `SEED = 20261110`, so reruns are identical. `requirements.txt` lists the six direct dependencies. Install from the lock file, which pins everything; installing from `requirements.txt` alone can pull a pre-release of `wrapt`.

## Data

Upworthy Research Archive, exploratory dataset (Matias et al., 2021; author correction 2024), CC BY 4.0, from https://osf.io/jd64p/. Not included in this repo.

| | |
| --- | --- |
| File | `upworthy-archive-exploratory-packages-03.12.2020.csv` (OSF Storage, `upworthy-archive-datasets/`) |
| Downloaded | 2026-11-13 |
| SHA-256 | `8368313b060f4015a0c6fb34e6d788163cee29554144aba9390b14922eb9d8ce` |
| Contents | 22,666 packages from 4,873 tests; 17 columns |

This version of the file has no randomization-flag column. Following the maintainers' 2024 correction, tests created from 2013-06-25 through the end of 2014-01-10 are treated as not randomized and excluded (see ANALYSIS_PLAN.md, Phase 1).

To verify your copy: `shasum -a 256 data/raw/upworthy-archive-exploratory-packages-03.12.2020.csv`
