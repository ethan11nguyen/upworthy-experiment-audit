"""Phase 7: protocol comparison by simulation.

7.1 Build the simulated world: 20,000 stories, each copying a real test's design
    (number of arms, impressions per arm, baseline CTR). Each arm gets a TRUE
    effect on the log-odds scale drawn from N(0, tau2), with tau2 from Phase 5
    (generator G1). Clicks are drawn from those true CTRs.
    Checks: the simulator gives back the tau2 we put in, and fake data looks
    like the real data (apparent top-arm lift, share of omnibus p < 0.05).
    All-null world (tau2 = 0) for the done-when check.
7.2 Protocols P0, P1, P4 and their metrics.          (next step)
7.3 Three seeds, done-when checks, outputs.           (next step)

Inputs come only from results/ (design table, tau2.json, Phase 3 p-values for the
"does it look real" comparison). No raw data needed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
DESIGN_FILE = ROOT / "results" / "tests_design.csv"
TAU_FILE = ROOT / "results" / "tau2.json"
PVAL_FILE = ROOT / "results" / "tests_pvalues.csv"
TEST = "clickability_test_id"
SEED = 20261110
N_STORIES = 20_000      # pre-registered: stories per run


def load_designs() -> pd.DataFrame:
    """One row per real test: arms, impressions per arm, baseline CTR.

    The zero-click test is left out: a 0% baseline has no log-odds, so no story
    can be built on it (same test Phase 6 set aside).
    """
    d = pd.read_csv(DESIGN_FILE)
    d = d[d["pooled_ctr"] > 0].sort_values(TEST).reset_index(drop=True)
    return d[[TEST, "n_arms", "mean_arm_imp", "pooled_ctr"]]


def make_stories(designs: pd.DataFrame, tau2: float, rng, n_stories: int = N_STORIES) -> pd.DataFrame:
    """Long table, one row per arm of each simulated story.

    1. Pick a real test at random (with replacement) for each story: it supplies
       the number of arms, impressions per arm and baseline CTR.
    2. Each arm's true log-odds = baseline log-odds + effect, effect ~ N(0, tau2).
    3. Observed clicks ~ Binomial(impressions, true CTR).
    """
    pick = rng.integers(0, len(designs), n_stories)
    s = designs.iloc[pick].reset_index(drop=True)
    s["story"] = np.arange(n_stories)

    arms = s.loc[s.index.repeat(s["n_arms"])].reset_index(drop=True)
    arms["arm"] = arms.groupby("story").cumcount()
    arms["imp"] = arms["mean_arm_imp"].round().astype(int)       # equal split, as designed

    base = np.log(arms["pooled_ctr"] / (1 - arms["pooled_ctr"]))
    effect = rng.normal(0.0, np.sqrt(tau2), len(arms))
    true_lo = base + effect
    arms["true_ctr"] = 1 / (1 + np.exp(-true_lo))
    arms["clicks"] = rng.binomial(arms["imp"], arms["true_ctr"])
    return arms[["story", TEST, "arm", "imp", "true_ctr", "clicks"]]


# ---------- checks: does the fake world behave like we told it to, and like the real one?

def tau2_dl(arms: pd.DataFrame) -> float:
    """Same DerSimonian-Laird estimate as Phase 5, run on simulated clicks."""
    n, c = arms["imp"], arms["clicks"]
    y = np.log((c + 0.5) / (n - c + 0.5))
    w = 1 / (1 / (c + 0.5) + 1 / (n - c + 0.5))
    t = pd.DataFrame({"story": arms["story"], "w": w, "wy": w * y, "wy2": w * y * y, "w2": w * w})
    g = t.groupby("story").sum()
    q = g["wy2"] - g["wy"] ** 2 / g["w"]                  # spread of arms around their story mean
    df = arms.groupby("story").size() - 1                 # spread expected from noise alone
    C = g["w"] - g["w2"] / g["w"]
    return max(0.0, (q.sum() - df.sum()) / C.sum())


def apparent_lift(arms: pd.DataFrame) -> pd.Series:
    """Observed top-CTR arm vs pooled rest, exp(log-odds diff) - 1 (selection-biased, as in Phase 3)."""
    a = arms.assign(ctr=arms["clicks"] / arms["imp"])
    top = a.loc[a.sort_values(["story", "ctr", "arm"], ascending=[True, False, True])
                 .groupby("story").head(1).index]
    tot = a.groupby("story")[["imp", "clicks"]].sum()
    top = top.set_index("story")
    rest_n = tot["imp"] - top["imp"]
    rest_c = tot["clicks"] - top["clicks"]
    y_top = np.log((top["clicks"] + 0.5) / (top["imp"] - top["clicks"] + 0.5))
    y_rest = np.log((rest_c + 0.5) / (rest_n - rest_c + 0.5))
    return np.exp(y_top - y_rest) - 1


def omnibus_p(arms: pd.DataFrame) -> pd.Series:
    """Pearson chi-square on the k x 2 table, chi-square reference only (a quick look, not Phase 3's MC rule)."""
    tot = arms.groupby("story")[["imp", "clicks"]].transform("sum")
    p = tot["clicks"] / tot["imp"]
    e1 = arms["imp"] * p
    e0 = arms["imp"] * (1 - p)
    o1 = arms["clicks"]
    o0 = arms["imp"] - arms["clicks"]
    with np.errstate(divide="ignore", invalid="ignore"):
        cell = (o1 - e1) ** 2 / e1 + (o0 - e0) ** 2 / e0
    stat = cell.fillna(0).groupby(arms["story"]).sum()
    k = arms.groupby("story").size()
    return pd.Series(chi2.sf(stat, k - 1), index=stat.index)


def step_7_1() -> None:
    designs = load_designs()
    tau2 = json.loads(TAU_FILE.read_text())["real"]["tau2"]
    real = pd.read_csv(PVAL_FILE)
    real_lift = real["apparent_lift"].median()
    real_sig = (real["p_omnibus"] < 0.05).mean()

    print(f"7.1  {len(designs):,} real designs; {N_STORIES:,} stories per run; tau2 = {tau2:.4f}\n")
    print(f"{'world':<10}{'tau2 in':>9}{'tau2 back':>11}{'median apparent lift':>22}{'omnibus p<.05':>15}")
    print(f"{'REAL DATA':<10}{'':>9}{'':>11}{real_lift:>21.1%} {real_sig:>14.1%}")
    for name, t2, sub in [("G1", tau2, 71), ("all-null", 0.0, 72)]:
        arms = make_stories(designs, t2, np.random.default_rng([SEED, sub, 0]))
        lift = apparent_lift(arms).median()
        sig = (omnibus_p(arms) < 0.05).mean()
        print(f"{name:<10}{t2:>9.4f}{tau2_dl(arms):>11.4f}{lift:>21.1%} {sig:>14.1%}")
        if name == "G1":
            print(f"{'':<10}({len(arms):,} arms; mean {len(arms) / N_STORIES:.2f} per story; "
                  f"true CTR range {arms['true_ctr'].min():.4f}-{arms['true_ctr'].max():.4f})")


if __name__ == "__main__":
    step_7_1()
