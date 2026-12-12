# Analysis plan (v2)

Frozen 2026-11-13, before the data was downloaded. Any later change goes in
"Deviations" at the bottom with a date and reason; text above that section is
not edited.

**Tiers.** [core] ships in v1. [v1.1] is added only after v1 is finished,
dashboard and memo included.

## Pre-specified constants

- SEED = 20261110 for every random step; tests processed in sorted-ID order.
- Scale: log-odds. y = log((clicks + 0.5) / (impressions - clicks + 0.5)),
  variance v = 1/(clicks + 0.5) + 1/(impressions - clicks + 0.5).
  Relative lift reported as exp(difference) - 1.
- "Lift" = one arm vs the pooled other arms of the same test.
- FDR: Benjamini-Hochberg, q = 0.05. Tests two-sided at alpha = 0.05 unless stated.
- Sparse rule: any expected count < 5 -> Monte Carlo p-value, 99,999 resamples.
- SRM flag: chi-square goodness-of-fit vs an equal split, p < 0.001.
  Equal allocation is an assumption; revisit if Phase 2 flags far more than ~0.1%.
- Power audit: MDE = 20% relative lift, 80% power, two arms.
- Held-out split: 80% select / 20% estimate, 20 seeds.
- Simulation: 20,000 stories per run, equal total impressions per protocol.
- Uncertainty: 95% bootstrap CIs (2,000 resamples of tests) on the memo's
  headline numbers.
- Null twin: a copy of the cleaned data with clicks redrawn at each test's
  pooled CTR. Every phase must find nothing on it.
- Wording: "not supported by the data", never "false" or "not real".

## Phase 1: Load and clean (01_load_clean.py) [core]

- In: the exploratory packages CSV in data/raw/ (exact name confirmed at download).
- Steps, in order, each applied to whole tests:
  1. Assert required columns. Resolve the randomization flag: `problem`, else
     `randomization_imbalace_risk`, else derive from created_at between
     2013-06-25 and 2014-01-10, widened by one day each side.
  2. Drop exact duplicate rows.
  3. Drop tests with flag = 1.
  4. Drop tests with any package where impressions or clicks is missing,
     impressions <= 0, or clicks > impressions.
  5. Drop tests left with fewer than 2 packages.
  Same-headline-same-image arms inside a test are kept and marked.
- Out: data/processed/packages_clean.parquet; results/cleaning_log.csv
- Done when: rows in - rows removed = rows out (asserted); step 3 removes
  roughly 22% of tests; every remaining test has >= 2 valid arms.

## Phase 2: Explore structure only (02_explore.py) [core]

- Arms per test; impressions per arm; pooled CTR per test; tests per month;
  headline-only / image-only / both; `winner` flags per test (0, 1, 2+);
  share of tests where `winner` is the top-CTR arm, and where `winner` =
  `first_place`; SRM p-value per test; count of identical-stimulus arm pairs;
  columns checked against the documentation.
- No p-values or lifts for CTR differences in this phase.
- Out: results/tests_design.csv (one row per test); results/structure_summary.csv;
  figures/02_*.png
- Done when: one row per cleaned test; SRM-flag share and winner-flag counts
  reported.
- [v1.1] A/A check: p-values of identical-stimulus pairs should be uniform
  (only if 100+ pairs exist).

## Phase 3: One omnibus test per experiment (03_per_test_tests.py) [core]

- k x 2 table (clicks, non-clicks). Pearson chi-square with correction=False
  when every expected count >= 5; otherwise the same statistic with a seeded
  Monte Carlo null. Zero total clicks -> p = 1.
- Record: p_omnibus, method used, min expected count, top-CTR arm, apparent
  lift of top arm vs pooled rest (labelled selection-biased) with a widened
  interval, z = norm.ppf(1 - 0.025/k).
- Out: results/tests_pvalues.csv; figures/03_pvalue_hist.png
- Done when: no missing p-values; a rerun is identical; 2-arm p-values match a
  hand check; on the null twin ~5% of p-values fall below 0.05.
- [v1.1] Monte Carlo p-value for every test; report BH decisions that flip.

## Phase 4: Multiple testing (04_fdr_correction.py) [core]

- Family A (any real difference?): all cleaned tests, BH on p_omnibus. Report
  significant uncorrected, significant after BH, and Benjamini-Yekutieli as one
  robustness row.
- Family B (was the published package better?): tests with exactly one
  `winner`. One-sided Fisher exact, winner vs pooled other arms, p x k capped
  at 1, then BH. Report the share of declared winners supported.
- Sensitivity: rerun without SRM-flagged tests.
- Out: results/fdr_summary.csv; results/tests_fdr.csv; figures/04_winner_counts.png
- Done when: BY count <= BH count <= uncorrected count; adjusted p-values
  reproduced by hand for the 5 smallest; null twin yields ~0 discoveries.
- [v1.1] Storey pi0 (lambda = 0.5).

## Phase 5: Winner's curse (05_winners_curse.py) [core]

- 5a Held-out check: per arm, take a random 80% of impressions with clicks
  drawn hypergeometrically. Pick the top arm on the 80%; measure the same arm
  vs pooled rest on the 20%. Pool across tests as observed clicks / clicks
  expected at the rest's CTR. 20 seeds. Report apparent vs held-out lift.
- 5b Effect spread: DerSimonian-Laird pooled within tests,
  tau2 = max(0, (sum Q_i - sum(k_i - 1)) / sum C_i), with w = 1/v,
  Q_i = sum w (y - ybar_i)^2, C_i = sum w - sum w^2 / sum w.
- Funnel plot: apparent top-arm lift vs test impressions, with the lift
  expected from noise alone overlaid.
- Out: results/winners_curse.csv; results/tau2.json; figures/05_heldout.png;
  figures/05_funnel.png
- Done when: on the null twin, held-out lift is 0 within error and tau2 is ~0.
- [v1.1] Shrinkage: arm effect = test mean + tau2/(tau2 + v) x (y - test mean);
  apparent vs shrunk lift in aggregate only; Paule-Mandel cross-check.

## Phase 6: Power audit (06_power_audit.py) [core]

- Per test: power to detect a 20% relative lift between two arms, each with
  the test's mean impressions per arm at its pooled CTR. Also power at
  5/10/30/50%, and each test's minimum detectable lift at 80% power.
  Phase 5 tau shown as a secondary "typical effect" reference.
  No test's own observed effect is used anywhere.
- Out: results/power.csv; figures/06_mde_distribution.png; figures/06_power_curve.png
- Done when: the function returns ~17% for CTR 1.52%, 3,569 impressions per
  arm, 20% lift.

## Phase 7: Protocol comparison, SIMULATION (07_design_and_simulate.py) [core]

- Truth: each simulated story takes a real test's design (arms, impressions,
  baseline CTR). Arm effects on log-odds drawn from N(0, tau2) (generator G1).
- False claim, defined now: the declared winner's true CTR <= the true mean
  CTR of the other arms.
- Protocols, same stories, same total impressions:
  - P0 historical: real design, publish top arm, every pick is a claim.
  - P1 = P0 + Family-B test + BH: claim only if significant.
  - P4 powered: 2 arms at the per-arm n for a 20% MDE; test as many stories as
    the budget allows; untested stories publish a random arm.
- Metrics: true CTR gain per story (all stories); claims per 1,000 stories;
  false-claim rate; reported / true lift among claims; Monte Carlo SE.
- Limits to state: stopping rules not modelled (this flatters P0); BH applied
  to a batch; inputs estimated from the same data; "every pick is a claim" is
  an assumption.
- Out: results/simulation.csv; figures/07_protocols.png
- Done when: an all-null run gives zero gain and ~no BH claims; P0 and P1 have
  identical gain; rankings hold across 3 seeds.
- [v1.1] P2 (P1 + shrunk lifts), P3 (2 random candidates, same traffic);
  generator G2 (share pi0 exactly null, rest N(0, tau2 / (1 - pi0))).

## Phase 8: Headline wording — cut from v1 and v1.1.

## Phase 9: Dashboard (Tableau Public) [core]

Three panels: Phase 4 winner counts, Phase 5 held-out vs apparent lift,
Phase 6 minimum-detectable-lift distribution.

## Phase 10: Memo and README [core]

One-page memo for a product manager: situation, findings with CIs,
recommendation (Phase 7), limitations. Sentence skeleton drafted in week 1.

## Timeline

About 10 hours a week; core v1 in 5-6 weeks. If behind, cut in this order:
any v1.1 item, then Tableau (replaced by static figures). Never cut the
held-out split, Family B, or the equal-traffic rule.

## Deviations

- 2026-11-15: Randomization flag. The downloaded file (03.12.2020) has no flag
  column, so Phase 1 uses the planned date fallback. Clarification: dates are
  per package, so a test is flagged if the span from its earliest to latest
  package creation overlaps the widened window (2013-06-24 up to 2014-01-12).
  Chosen after inspecting structure only; no clicks or CTRs examined.
  Result: 1,057 of 4,873 tests (21.7%). A start-date-only rule flags the same
  1,057; the unwidened window flags 1,050.
- 2026-11-15: Impossible values. Step 4 also drops tests with negative clicks,
  an impossible value the plan's list omitted.
- 2026-11-15: Duplicates. `Unnamed: 0` (row position in the full archive) is
  dropped before the exact-duplicate check; otherwise no two rows could match.
- 2026-11-15: Identical stimulus. Same headline and image does not mean same
  package: within such groups, excerpt varied in 454 of 876 and share_text in
  439. Two flags: `same_headline_image` (used for headline-only / image-only /
  both counts) and `identical_stimulus` (matches on headline, image, excerpt,
  lede, share_text, square; used for A/A pairs). `slug` is treated as a
  per-package identifier and excluded. Based on text fields only; no outcomes
  examined.
- 2026-11-16: Declared winners. Only 895 of 3,816 cleaned tests have exactly one
  `winner` (1 has two; 2,920 have none), and recording is skewed early: 85% of
  2013 Q1 tests vs 17-25% per quarter from 2014. Family B stays on these 895;
  claims are scoped to "tests with a recorded winner". Added sensitivity row:
  Family B restricted to tests created from 2014-01-12 onward.
- 2026-11-16: Secondary family (B-fp). Same method as Family B applied to the
  `first_place` arm in the 3,787 tests with exactly one. `first_place` is the
  top-CTR arm in 88.2% of these; its formula is undocumented.
- 2026-11-16: Phase 7 old practice. The winner is the top-CTR arm in 72.8% of
  winner tests (below the 80% threshold), so P0's editor picks the top arm with
  probability 0.728 and otherwise a uniformly random other arm.
  All three decided before any per-test p-values were computed.
- 2026-12-07: SRM by period. 18 tests flagged (about 4 expected). Rate is 2.9%
  in 2013 (10 of 340) vs 0.23% from 2014 (8 of 3,476); 2013 Q1 is higher than
  Q2, so no evidence the randomization window starts too late. Phase 4's
  existing sensitivity rows (without SRM-flagged tests; 2014-01-12 onward)
  cover this. Decided before any per-test p-values were computed.
- 2026-12-07: Clarification to the 2026-11-16 Phase 7 entry. The frozen plan
  had no 80% threshold; P0 "publish top arm" is replaced by the observed rate
  (0.728), decided from Phase 2 descriptives before any per-test p-values.
- 2026-12-11: Phase 6 zero-click test. One test has zero clicks in every arm
  (pooled CTR 0), so its power is undefined (a lift on 0% is still 0%). Its row
  stays in results/power.csv with power left blank; shares and medians use the
  other 3,815 tests. Clarification: "20% relative lift" is on the odds scale
  (log-odds difference = log 1.2), matching the plan's lift definition; at
  Upworthy's ~1% CTRs it is within a fraction of a point of a 20% CTR lift.
  Inputs are design only (mean impressions per arm, pooled CTR).
- 2026-12-12: Phase 7 details the plan left open, fixed before the protocol
  comparison was run. Stories resample the 3,815 tests with clicks (the
  zero-click test has no log-odds baseline) and split impressions equally at
  each test's mean per arm. P0's "every pick is a claim" uses the 0.728 editor
  rule. P1 applies Phase 4's Family-B test (one-sided Fisher vs pooled rest,
  p x k, BH) to P0's pick across the 20,000 stories. P4 tests stories in random
  order while the budget lasts, on 2 randomly chosen arms at the 20%-MDE per-arm
  n (Phase 6 formula, from the story's design CTR); it publishes the observed
  better arm and claims only if the same Family-B test + BH (across tested
  stories) supports it; untested stories publish a random arm. For P4 a claim
  is false if the winner's true CTR <= the other tested arm's. Gain is measured
  against the story's mean true CTR (a random pick). Check: Phase 5's estimator
  recovers tau2 of about 0.042 from simulated data generated at 0.0453 (about 7%
  low), so G1 effects may be slightly too small; stated as a limitation.
