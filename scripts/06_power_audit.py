"""Phase 6: power audit.

6.1 Power function on the log-odds scale + the plan's benchmark check
    (about 17% for CTR 1.52%, 3,569 impressions per arm, 20% lift),
    confirmed by simulating two-arm tests.
6.2 Power per test at 5/10/20/30/50% lift, minimum detectable lift at 80% power,
    share of tests underpowered.
6.3 Output files and figures.

Inputs per test come only from the design: mean impressions per arm and pooled CTR.
No test's own observed lift is used anywhere (that would be post-hoc power).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DESIGN_FILE = ROOT / "results" / "tests_design.csv"
TAU_FILE = ROOT / "results" / "tau2.json"           # Phase 5 effect spread
POWER_FILE = ROOT / "results" / "power.csv"
MDE_FIG = ROOT / "figures" / "06_mde_distribution.png"
CURVE_FIG = ROOT / "figures" / "06_power_curve.png"
TEST = "clickability_test_id"
SEED = 20261110
ALPHA = 0.05            # two-sided
TARGET_POWER = 0.80
MDE = 0.20              # pre-registered: 20% relative lift
N_SIM = 20_000
LIFTS = [0.05, 0.10, 0.20, 0.30, 0.50]
MAX_LIFT = 10.0         # search ceiling for the minimum detectable lift (= +1,000%)
N_BOOT = 2_000


def log_odds_var(n, p):
    """Plan's variance of one arm's log-odds, at its expected clicks n*p."""
    return 1 / (n * p + 0.5) + 1 / (n * (1 - p) + 0.5)


def power(p, n, lift, alpha=ALPHA):
    """Power of a two-sided z-test on the log-odds difference between two arms.

    p    : baseline CTR (the control arm)
    n    : impressions per arm
    lift : relative lift on the odds scale; the plan reports lift as exp(diff) - 1,
           so a 20% lift means the log-odds go up by log(1.2).
    """
    p = np.asarray(p, dtype=float)
    n = np.asarray(n, dtype=float)
    diff = np.log1p(lift)                         # true log-odds difference
    odds_b = p / (1 - p) * (1 + lift)
    p_b = odds_b / (1 + odds_b)                   # treated arm's CTR
    se = np.sqrt(log_odds_var(n, p) + log_odds_var(n, p_b))
    z = norm.ppf(1 - alpha / 2)
    # Significant if the estimate lands past +z*se or below -z*se.
    return norm.sf(z - diff / se) + norm.cdf(-z - diff / se)


def simulate_power(p, n, lift, rng, n_sim=N_SIM):
    """Same question by brute force: run n_sim fake two-arm tests, count significant ones."""
    odds_b = p / (1 - p) * (1 + lift)
    p_b = odds_b / (1 + odds_b)
    c_a = rng.binomial(n, p, n_sim)
    c_b = rng.binomial(n, p_b, n_sim)
    y_a = np.log((c_a + 0.5) / (n - c_a + 0.5))
    y_b = np.log((c_b + 0.5) / (n - c_b + 0.5))
    v = 1 / (c_a + 0.5) + 1 / (n - c_a + 0.5) + 1 / (c_b + 0.5) + 1 / (n - c_b + 0.5)
    z = (y_b - y_a) / np.sqrt(v)
    return np.mean(np.abs(z) > norm.ppf(1 - ALPHA / 2))


def step_6_1():
    p, n = 0.0152, 3569
    formula = power(p, n, MDE)
    sim = simulate_power(p, n, MDE, np.random.default_rng([SEED, 61]))
    mc_se = np.sqrt(sim * (1 - sim) / N_SIM)
    null = power(p, n, 0.0)
    print("6.1 benchmark: CTR 1.52%, 3,569 impressions per arm, 20% lift")
    print(f"  formula power    {formula:.3f}   (plan says about 0.17)")
    print(f"  simulated power  {sim:.3f}   (+/- {1.96 * mc_se:.3f}, {N_SIM:,} fake tests)")
    print(f"  power at 0% lift {null:.3f}   (must equal alpha = {ALPHA})")
    assert abs(formula - 0.17) < 0.01, "benchmark off"
    assert abs(formula - sim) < 3 * mc_se + 0.005, "formula and simulation disagree"
    assert abs(null - ALPHA) < 1e-12, "power at zero lift must be alpha"
    print("  checks passed")


def min_detectable_lift(p, n, target=TARGET_POWER):
    """Smallest lift with power >= target. Power rises with lift, so search for the crossing.

    There is no algebra shortcut: the treated arm's CTR, and so the standard error,
    change with the lift. brentq narrows the bracket [tiny, MAX_LIFT] until it finds
    the lift where power - target = 0.
    """
    if power(p, n, MAX_LIFT) < target:
        return np.nan                             # cannot reach 80% even at +1,000%
    return brentq(lambda lift: power(p, n, lift) - target, 1e-6, MAX_LIFT, xtol=1e-6)


def per_test_power() -> pd.DataFrame:
    """One row per test: design inputs, power at each lift, minimum detectable lift."""
    t = pd.read_csv(DESIGN_FILE).sort_values(TEST)
    out = t[[TEST, "n_arms", "mean_arm_imp", "pooled_ctr", "created"]].copy()
    # A test with zero clicks has CTR 0: any lift on 0 is still 0, so power is undefined.
    out["no_clicks"] = out["pooled_ctr"] <= 0
    ok = ~out["no_clicks"]
    for lift in LIFTS:
        col = f"power_{round(lift * 100)}"
        out[col] = np.nan
        out.loc[ok, col] = power(out.loc[ok, "pooled_ctr"], out.loc[ok, "mean_arm_imp"], lift)
    out["mde_80"] = np.nan
    out.loc[ok, "mde_80"] = [min_detectable_lift(p, n) for p, n in
                             zip(out.loc[ok, "pooled_ctr"], out.loc[ok, "mean_arm_imp"])]
    out["underpowered"] = out["power_20"] < TARGET_POWER   # NaN rows -> False; excluded below
    return out


def boot_ci(x: np.ndarray, stat, rng, n_boot=N_BOOT):
    """95% percentile bootstrap CI, resampling tests."""
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    reps = np.array([stat(x[i]) for i in idx])
    return np.percentile(reps, [2.5, 97.5])


def step_6_2(out: pd.DataFrame):
    ok = out[~out["no_clicks"]]
    print(f"\n6.2 power audit: {len(out):,} tests, {out['no_clicks'].sum()} with zero clicks "
          f"(power undefined, kept in the file, left out of the shares) -> {len(ok):,} audited")
    rng = np.random.default_rng([SEED, 62])
    p20 = ok["power_20"].to_numpy()
    share = np.mean(p20 < TARGET_POWER)
    lo, hi = boot_ci(p20, lambda x: np.mean(x < TARGET_POWER), rng)
    med = np.median(p20)
    mlo, mhi = boot_ci(p20, np.median, rng)
    print(f"  underpowered (< 80% power at 20% lift): {share:.2%}  (95% CI {lo:.2%} to {hi:.2%})"
          f"  -> {np.sum(p20 >= TARGET_POWER)} test(s) reach 80%")
    print(f"  median power at 20% lift: {med:.1%}  (95% CI {mlo:.1%} to {mhi:.1%})")
    print("  power at each lift (median, and share of tests reaching 80%):")
    for lift in LIFTS:
        col = ok[f"power_{round(lift * 100)}"]
        print(f"    {lift:>4.0%} lift: median {col.median():6.1%}   reach 80%: {np.mean(col >= TARGET_POWER):6.2%}")
    mde = ok["mde_80"]
    q = mde.quantile([0.25, 0.5, 0.75])
    print(f"  minimum detectable lift at 80% power: median {q[0.5]:.0%} "
          f"(middle half {q[0.25]:.0%} to {q[0.75]:.0%}); "
          f"{mde.isna().sum()} test(s) can't reach 80% even at +1,000%")
    # Check: plugging each test's MDE back into power() must return 80%.
    back = power(ok["pooled_ctr"], ok["mean_arm_imp"], mde.fillna(0.2))[mde.notna()]
    assert np.allclose(back, TARGET_POWER, atol=1e-4), "MDE does not invert power()"
    # Check: power must rise with lift for every test.
    cols = [f"power_{round(l * 100)}" for l in LIFTS]
    assert (np.diff(ok[cols].to_numpy(), axis=1) > 0).all(), "power not increasing in lift"
    print("  checks passed (MDE gives back 80% power; power rises with lift in every test)")


def typical_lift() -> float:
    """Phase 5 tau (SD of true arm effects, log-odds) as a relative lift: exp(tau) - 1."""
    tau = json.loads(TAU_FILE.read_text())["real"]["tau"]
    return float(np.expm1(tau))


def save_mde_figure(ok: pd.DataFrame, typ: float):
    mde = ok["mde_80"].dropna() * 100
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(mde.clip(upper=200), bins=np.arange(0, 205, 5), color="tab:blue", alpha=0.8)
    lines = ((MDE * 100, "tab:red", "-", f"target the plan cares about: {MDE:.0%}"),
             (typ * 100, "tab:orange", "--", f"typical true effect (Phase 5 tau): {typ:.0%}"),
             (mde.median(), "black", ":", f"median test can reliably see: {mde.median() / 100:.0%}"))
    for x, color, style, label in lines:
        ax.axvline(x, color=color, ls=style, lw=2, label=label)
    ax.set(xlabel="Minimum detectable lift at 80% power (%, capped at 200)",
           ylabel="Number of tests",
           title="Almost every test could only reliably see lifts far above 20%")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(MDE_FIG, dpi=150)
    plt.close(fig)


def save_power_curve(ok: pd.DataFrame, typ: float):
    lifts = np.linspace(0, 1.0, 101)
    grid = np.array([power(ok["pooled_ctr"], ok["mean_arm_imp"], l) for l in lifts])  # lift x test
    q25, q50, q75 = np.percentile(grid, [25, 50, 75], axis=1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.fill_between(lifts * 100, q25 * 100, q75 * 100, color="tab:blue", alpha=0.25,
                    label="middle half of tests")
    ax.plot(lifts * 100, q50 * 100, color="tab:blue", lw=2, label="median test")
    ax.axhline(TARGET_POWER * 100, color="grey", lw=1, ls="--", label="80% power")
    ax.axvline(MDE * 100, color="tab:red", lw=2, label=f"{MDE:.0%} lift (plan)")
    ax.axvline(typ * 100, color="tab:orange", lw=2, ls="--", label=f"typical true effect {typ:.0%}")
    ax.set(xlabel="True lift of the better headline (%)", ylabel="Chance the test detects it (%)",
           ylim=(0, 100), title="Power of Upworthy's tests by size of the true lift")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(CURVE_FIG, dpi=150)
    plt.close(fig)


def step_6_3(out: pd.DataFrame):
    ok = out[~out["no_clicks"]]
    typ = typical_lift()
    out["power_typical"] = np.nan
    out.loc[~out["no_clicks"], "power_typical"] = power(ok["pooled_ctr"], ok["mean_arm_imp"], typ)
    print(f"\n6.3 outputs. Typical true effect from Phase 5: tau -> {typ:.1%} lift; "
          f"median power to detect it {out['power_typical'].median():.1%}")
    out.to_csv(POWER_FILE, index=False)
    save_mde_figure(ok, typ)
    save_power_curve(ok, typ)
    # Done-when checks
    back = pd.read_csv(POWER_FILE)
    assert len(back) == len(pd.read_csv(DESIGN_FILE)), "power.csv must have one row per test"
    assert back[TEST].is_unique
    assert back.loc[back["no_clicks"], "power_20"].isna().all()
    assert abs(power(0.0152, 3569, MDE) - 0.17) < 0.01
    print(f"  wrote {POWER_FILE.relative_to(ROOT)}, {MDE_FIG.relative_to(ROOT)}, "
          f"{CURVE_FIG.relative_to(ROOT)}")
    print("  done-when checks passed (one row per test; benchmark ~17%) -> PHASE 6 DONE")


if __name__ == "__main__":
    step_6_1()
    out = per_test_power()
    step_6_2(out)
    step_6_3(out)
