# Memo: How many of our A/B-test winners were real?

**To:** Product manager, content experimentation
**From:** Ethan Nguyen
**Date:** December 19, 2026
**Data:** Upworthy Research Archive, 3,816 headline tests (2013 to 2015)

## Situation

Upworthy ran thousands of headline A/B tests and published whichever version the editors declared the winner. Each test showed 2 to 14 versions of a story (median 5) to a few thousand readers per version. The process did not account for the fact that thousands of tests were run at once, so some winners were bound to be luck. I audited every test to measure how much.

## Findings

All numbers are point estimates with 95% confidence intervals (bootstrap, 2,000 resamples of tests).

1. **Only 16% of declared winners are supported by the data** (143 of 895; CI 12% to 19%). That is after a correction for running many tests at once (Benjamini-Hochberg, 5% false discovery rate). From 2014 onward the share is lower, 12% (CI 8% to 17%), so winners from 2013 held up far more often than later ones.
2. **Winning lifts were overstated by about 41%** (CI 39% to 42%). When the winner is picked and measured on the same readers, it looks 41% better than the other versions. Measured on held-out readers, the same version is 25% better (CI 23% to 26%). Headlines do matter, but by less than the dashboards said.
3. **99.97% of tests were too small to find a typical effect** (CI 99.9% to 100%). A real headline effect is usually around 24%. At the planned target of a 20% lift, the median test had a 13% chance of detecting it. The median test could only reliably detect a 77% lift.

Together: most tests could not tell a good headline from a lucky one, and the editors' picks absorbed that luck.

## Recommendation

**Keep testing and publishing the same way, but only announce a winner when it passes the correction (protocol P1).** I compared three protocols in a simulation built from the real tests (same stories, same traffic):

| Protocol | Extra clicks vs. a random pick | Claimed winners that are not truly better |
| --- | --- | --- |
| P0: today (every pick is a winner) | 13.4% | 25.3% |
| **P1: today + correction before claiming** | **13.4%** | **0.2%** |
| P4: fewer, larger two-version tests | 1.9% | 0.1% |

P1 keeps every click the current process earns and cuts unsupported winner claims from about 1 in 4 to about 1 in 500. It costs nothing to run, since only the reporting changes. P4 is almost as accurate but gives up about 85% of the click gain, so I would save it for the rare test where an exact lift number drives a big decision.

**One caveat:** P1's reported lifts are still inflated (77% reported vs. 51% true, in the simulation). Quote held-out lifts, not the raw ones.

## Limitations

- **Final totals only.** The archive has no click counts over time, so early stopping ("peeking") cannot be checked. If editors stopped tests early, today's process is worse than shown here.
- **Declared winners are sparse.** Only 895 of 3,816 tests recorded a winner, mostly in early 2013, so finding 1 applies to tests with a recorded winner.
- **The simulation's inputs come from the same data.** Its effect sizes may be about 7% too small, and batch correction is simpler than correcting tests one at a time.
- **Excluded tests.** 1,057 tests from mid-2013 were dropped because their randomization was broken (per the archive's maintainers).

Interactive dashboard: [Tableau Public](https://public.tableau.com/app/profile/ethan.nguyen1479/viz/UpworthyExperimentAuditHowmanyABtestwinnerswerereal/Upworthyaudit). Code and full method: this repository (`ANALYSIS_PLAN.md`, `results/memo_numbers.csv`).
