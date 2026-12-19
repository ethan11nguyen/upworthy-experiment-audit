"""Phase 10.1: 95% CIs on the memo's headline numbers.

The plan fixes the method: 95% bootstrap CIs from 2,000 resamples of whole tests.
Each resample redoes the WHOLE calculation, not just an average. For the share of
declared winners supported, that means rerunning BH on every resample, because
BH looks at all the p-values together (each one's cutoff depends on its rank).

Numbers and where they come from:
  winners supported   Phase 4 Family B: resample the 895 tests, redo BH  (also 2014+ row)
  lifts overstated    Phase 5 held-out split: resample tests, recompute apparent
                      and held-out lift from the SAME draws, then 1 - held-out / apparent
  underpowered share  Phase 6: resample the 3,815 tests with clicks; share under 80%
  median MDE          Phase 6: same resamples, median minimum detectable lift
  typical effect      Phase 5 tau2 CI (already bootstrapped), shown as exp(tau) - 1
  Phase 7 protocols   simulation, so the interval is Monte Carlo noise across the 3 seeds,
                      not a bootstrap of tests (labelled as such)

Checks: every estimate matches the phase that produced it; the Phase 5 lift CIs are
reproduced exactly (same seed); every interval contains its estimate.
Out: results/memo_numbers.csv
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CLEAN_FILE = ROOT / "data" / "processed" / "packages_clean.parquet"
OUT_FILE = RESULTS / "memo_numbers.csv"
TEST = "clickability_test_id"
SEED = 20261110
N_BOOT = 2_000
Q = 0.05            # BH false discovery rate
POWER_GOAL = 0.80


def load_phase5():
    """Reuse held_out() from the Phase 5 script, so the split is identical."""
    spec = importlib.util.spec_from_file_location("phase5", ROOT / "scripts" / "05_winners_curse.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def percentile_ci(draws: np.ndarray) -> tuple:
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def row(key, est, lo, hi, interval, meaning):
    assert lo <= est <= hi, f"{key}: estimate {est} outside its interval {lo} to {hi}"
    return {"key": key, "estimate": est, "lo": lo, "hi": hi,
            "interval": interval, "meaning": meaning}


def bh_share(p: np.ndarray) -> float:
    return float(np.mean(stats.false_discovery_control(p, method="bh") <= Q))


def winners_supported(fdr: pd.DataFrame, subset: str, seed_tag: int) -> tuple:
    """Resample the tests with a declared winner; rerun BH on each resample."""
    p = fdr["winner_p_x_k"].dropna().to_numpy()
    est = bh_share(p)
    rng = np.random.default_rng([SEED, seed_tag])
    draws = np.array([bh_share(p[rng.integers(0, len(p), len(p))]) for _ in range(N_BOOT)])
    print(f"  {subset:16s} {est:6.1%} of {len(p)} declared winners supported"
          f"   95% CI {np.percentile(draws, 2.5):.1%} to {np.percentile(draws, 97.5):.1%}")
    return est, *percentile_ci(draws), len(p)


def lift_overstated(phase5) -> dict:
    """Apparent and held-out lift from the same resampled tests, then the gap between them."""
    df = pd.read_parquet(CLEAN_FILE).sort_values(TEST, kind="stable").reset_index(drop=True)
    per_test = phase5.held_out(df, [SEED, 51]).groupby(level=0).mean()
    rng = np.random.default_rng([SEED, 500])              # Phase 5's bootstrap seed -> same draws
    idx = rng.integers(0, len(per_test), size=(N_BOOT, len(per_test)))
    lifts = {}
    for half in ("sel", "hold"):
        obs = per_test[f"{half}_obs"].to_numpy()
        exp = per_test[f"{half}_exp"].to_numpy()
        lifts[half] = (obs.sum() / exp.sum() - 1, obs[idx].sum(axis=1) / exp[idx].sum(axis=1) - 1)
    over_est = 1 - lifts["hold"][0] / lifts["sel"][0]
    over_draws = 1 - lifts["hold"][1] / lifts["sel"][1]
    return {"sel": (lifts["sel"][0], *percentile_ci(lifts["sel"][1])),
            "hold": (lifts["hold"][0], *percentile_ci(lifts["hold"][1])),
            "over": (over_est, *percentile_ci(over_draws))}


def power_numbers(power: pd.DataFrame) -> dict:
    """Underpowered share, median power and median MDE, resampling tests with clicks."""
    p = power.loc[power["power_20"].notna()]
    pw, mde = p["power_20"].to_numpy(), p["mde_80"].to_numpy()
    idx = np.random.default_rng([SEED, 1003]).integers(0, len(p), size=(N_BOOT, len(p)))
    # One test can't reach 80% power even at +1,000% (mde_80 blank); like Phase 6, the
    # median skips it. nanmedian does that inside every resample too.
    return {"n": len(p),
            "under": (float(np.mean(pw < POWER_GOAL)), *percentile_ci(np.mean(pw[idx] < POWER_GOAL, axis=1))),
            "median_power": (float(np.median(pw)), *percentile_ci(np.median(pw[idx], axis=1))),
            "median_mde": (float(np.nanmedian(mde)), *percentile_ci(np.nanmedian(mde[idx], axis=1)))}


def protocol_rows(sim: pd.DataFrame) -> list:
    """Mean over the 3 seeds; 95% Monte Carlo interval from the seeds' standard errors."""
    g1 = sim.loc[sim["world"] == "G1"]
    rows = []
    for proto, s in g1.groupby("protocol"):
        for col, se_col, label in (("false_claim_rate", "false_claim_se", "false-claim rate"),
                                   ("gain_rel", None, "click gain vs a random pick")):
            est = s[col].mean()
            if se_col:
                se = np.sqrt((s[se_col] ** 2).sum()) / len(s)
            else:   # gain_se is per 10k impressions; rescale it to the relative gain
                se = np.sqrt(((s["gain_se"] * s[col] / s["gain_per_10k"]) ** 2).sum()) / len(s)
            key = f"{proto}_{'false_claims' if se_col else 'gain'}"
            rows.append(row(key, est, est - 1.96 * se, est + 1.96 * se,
                            "Monte Carlo 95% (simulation, 3 seeds)", f"Phase 7 {proto}: {label}"))
        for col in ("reported_lift", "true_lift"):
            if s[col].notna().all():
                v = s[col].mean()
                rows.append(row(f"{proto}_{col}", v, s[col].min(), s[col].max(),
                                "range over 3 seeds", f"Phase 7 {proto}: {col.replace('_', ' ')} among claims"))
    return rows


def main() -> None:
    fdr = pd.read_csv(RESULTS / "tests_fdr.csv")
    summary = pd.read_csv(RESULTS / "fdr_summary.csv")
    rows = []

    print("Phase 4, declared winners supported after BH (resample tests, redo BH):")
    for subset, mask, tag in (("all", slice(None), 1001), ("from 2014-01-12", fdr["from_2014"], 1002)):
        est, lo, hi, n = winners_supported(fdr.loc[mask], subset, tag)
        ref = summary.query("family == 'B: declared winner' and subset == @subset").iloc[0]
        assert n == ref["tests"] and abs(est - ref["share_bh"]) < 1e-12, f"Family B {subset} differs from Phase 4"
        key = "winners_supported" if subset == "all" else "winners_supported_2014"
        rows.append(row(key, est, lo, hi, "bootstrap 95% (2,000 resamples of tests)",
                        f"Share of {n} declared winners supported after BH ({subset})"))

    print("\nPhase 5, winner's curse (rerunning the 20-seed held-out split):")
    wc = lift_overstated(load_phase5())
    ref = pd.read_csv(RESULTS / "winners_curse.csv").set_index("data").loc["real"]
    for half in ("sel", "hold"):
        for i, col in enumerate(("lift", "lo", "hi")):
            assert abs(wc[half][i] - ref[f"{half}_{col}"]) < 1e-9, f"Phase 5 {half}_{col} not reproduced"
    for key, (est, lo, hi), meaning in (
            ("apparent_lift", wc["sel"], "Top arm's lift, picked and measured on the same data"),
            ("heldout_lift", wc["hold"], "Same arm's lift on held-out readers"),
            ("lift_overstated", wc["over"], "Share of the apparent lift that does not hold up")):
        print(f"  {meaning:52s} {est:6.1%}   95% CI {lo:.1%} to {hi:.1%}")
        rows.append(row(key, est, lo, hi, "bootstrap 95% (2,000 resamples of tests)", meaning))

    tau = json.loads((RESULTS / "tau2.json").read_text())["real"]
    typical = [float(np.exp(np.sqrt(tau[k])) - 1) for k in ("tau2", "tau2_lo", "tau2_hi")]
    rows.append(row("typical_true_effect", *typical, "bootstrap 95% (Phase 5 tau2 CI)",
                    "Typical size of a real headline effect, exp(tau) - 1"))
    print(f"  typical true effect, exp(tau) - 1                     {typical[0]:6.1%}"
          f"   95% CI {typical[1]:.1%} to {typical[2]:.1%}")

    print("\nPhase 6, power audit (resample tests with clicks):")
    power = pd.read_csv(RESULTS / "power.csv")
    pw = power_numbers(power)
    assert abs(pw["median_mde"][0] - power["mde_80"].median()) < 1e-12, "median MDE differs from Phase 6"
    for key, meaning in (("under", "Tests under 80% power to detect a 20% lift"),
                         ("median_power", "Median power to detect a 20% lift"),
                         ("median_mde", "Median minimum detectable lift at 80% power")):
        est, lo, hi = pw[key]
        print(f"  {meaning:52s} {est:6.2%}   95% CI {lo:.2%} to {hi:.2%}")
        rows.append(row({"under": "underpowered", "median_power": "median_power_20",
                         "median_mde": "median_mde"}[key], est, lo, hi,
                        "bootstrap 95% (2,000 resamples of tests)", f"{meaning} ({pw['n']:,} tests)"))

    print("\nPhase 7, protocols (simulation; interval = Monte Carlo noise across 3 seeds):")
    sim_rows = protocol_rows(pd.read_csv(RESULTS / "simulation.csv"))
    for r in sim_rows:
        print(f"  {r['meaning']:52s} {r['estimate']:6.1%}   {r['lo']:.1%} to {r['hi']:.1%}")
    rows += sim_rows

    out = pd.DataFrame(rows)
    out.to_csv(OUT_FILE, index=False)
    print(f"\nchecks passed: Phase 4 and 5 estimates reproduced, every interval contains its estimate")
    print("wrote", OUT_FILE.relative_to(ROOT))


if __name__ == "__main__":
    main()
