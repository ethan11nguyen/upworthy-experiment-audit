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
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DESIGN_FILE = ROOT / "results" / "tests_design.csv"
TEST = "clickability_test_id"
SEED = 20261110
ALPHA = 0.05            # two-sided
TARGET_POWER = 0.80
MDE = 0.20              # pre-registered: 20% relative lift
N_SIM = 20_000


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


if __name__ == "__main__":
    step_6_1()
