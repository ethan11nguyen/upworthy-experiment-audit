"""Phase 3: one omnibus chi-square test per experiment."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CLEAN_FILE = ROOT / "data" / "processed" / "packages_clean.parquet"
PVALUE_FILE = ROOT / "results" / "tests_pvalues.csv"
TEST = "clickability_test_id"
SEED = 20261110
N_SIM = 99_999
MIN_EXPECTED = 5


def chi2_stat(clicks, imps, rate):
    """Pearson chi-square for a k x 2 table (clicks, non-clicks), no correction."""
    exp_click = imps * rate
    exp_non = imps * (1 - rate)
    return ((clicks - exp_click) ** 2 / exp_click
            + ((imps - clicks) - exp_non) ** 2 / exp_non).sum(axis=-1)


def omnibus(clicks, imps, rng):
    """Return (p-value, method, smallest expected count) for one test."""
    total = clicks.sum()
    if total == 0:
        return 1.0, "no clicks", 0.0
    rate = total / imps.sum()
    min_exp = min((imps * rate).min(), (imps * (1 - rate)).min())
    observed = chi2_stat(clicks, imps, rate)
    if min_exp >= MIN_EXPECTED:
        return stats.chi2.sf(observed, df=len(imps) - 1), "chi2", min_exp
    sims = rng.multivariate_hypergeometric(imps, total, size=N_SIM)
    exceed = (chi2_stat(sims, imps, rate) >= observed - 1e-9).sum()
    return (exceed + 1) / (N_SIM + 1), "monte carlo", min_exp

def log_odds(c, n):
    """Log-odds of clicking and its variance, with +0.5 so zero clicks don't break the log."""
    return np.log((c + 0.5) / (n - c + 0.5)), 1 / (c + 0.5) + 1 / (n - c + 0.5)


def top_arm_lift(clicks, imps):
    """Top-CTR arm vs the pooled rest: relative lift and a widened interval."""
    k = len(imps)
    top = int(np.argmax(clicks / imps))
    y1, v1 = log_odds(clicks[top], imps[top])
    y0, v0 = log_odds(clicks.sum() - clicks[top], imps.sum() - imps[top])
    d, se = y1 - y0, np.sqrt(v1 + v0)
    z = stats.norm.ppf(1 - 0.025 / k)
    return top, np.expm1(d), np.expm1(d - z * se), np.expm1(d + z * se)

def run_all(df: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for test_id, g in df.groupby(TEST, sort=True):
        clicks = g["clicks"].to_numpy(dtype=np.int64)
        imps = g["impressions"].to_numpy(dtype=np.int64)
        p, method, min_exp = omnibus(clicks, imps, rng)
        top, lift, lo, hi = top_arm_lift(clicks, imps)
        rows.append({TEST: test_id, "n_arms": len(g), "p_omnibus": p,
                     "method": method, "min_expected": min_exp,
                     "top_row": g.index[top], "apparent_lift": lift,
                     "lift_lo": lo, "lift_hi": hi})
    return pd.DataFrame(rows).set_index(TEST)


def hand_check(df: pd.DataFrame, out: pd.DataFrame) -> None:
    """Compare our chi-square p-values with scipy's on every formula-based test."""
    chi = out.index[out["method"] == "chi2"]
    diffs = {}
    for test_id, g in df[df[TEST].isin(chi)].groupby(TEST):
        table = np.column_stack([g["clicks"], g["impressions"] - g["clicks"]])
        diffs[test_id] = abs(stats.chi2_contingency(table, correction=False).pvalue
                             - out.at[test_id, "p_omnibus"])
    diffs = pd.Series(diffs)
    two = out.loc[chi, "n_arms"] == 2
    print(f"\nhand check vs scipy: {len(diffs)} tests ({two.sum()} with 2 arms), "
          f"largest difference {diffs.max():.1e}")


def null_twin(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Same tests, clicks redrawn at each test's pooled CTR: no arm differs."""
    g = df.groupby(TEST)
    rate = g["clicks"].transform("sum") / g["impressions"].transform("sum")
    clicks = rng.binomial(df["impressions"].to_numpy(dtype=np.int64), rate.to_numpy())
    return df.assign(clicks=clicks)

def save_hist(out: pd.DataFrame, twin_out: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(0, 1, 21)
    ax.hist(out["p_omnibus"], bins=bins, alpha=0.7, label="real data")
    ax.hist(twin_out["p_omnibus"], bins=bins, histtype="step", color="black", label="null twin")
    ax.set(xlabel="Omnibus p-value", ylabel="Tests", title="Per-test p-values: real vs null twin")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "03_pvalue_hist.png", dpi=150)
    plt.close(fig)

def main() -> None:
    df = pd.read_parquet(CLEAN_FILE)
    out = run_all(df, np.random.default_rng(SEED))

    print("tests:", len(out))
    print("\nmethod used:\n", out["method"].value_counts(), sep="")
    print("\nmissing p-values:", out["p_omnibus"].isna().sum())
    print(f"share with p < 0.05: {(out['p_omnibus'] < 0.05).mean():.1%} (about 5% if no headline mattered)")

    hand_check(df, out)
    twin = null_twin(df, np.random.default_rng([SEED, 1]))
    twin_out = run_all(twin, np.random.default_rng([SEED, 2]))
    print(f"null twin: share with p < 0.05 = {(twin_out['p_omnibus'] < 0.05).mean():.1%} (should be about 5%)")
    print(f"\napparent lift of top arm (selection-biased): median {out['apparent_lift'].median():.1%}")
    print(f"  interval excludes 0: {(out['lift_lo'] > 0).mean():.1%} of tests")
    save_hist(out, twin_out)

    out.to_csv(PVALUE_FILE)
    print("\nwrote", PVALUE_FILE.relative_to(ROOT))

if __name__ == "__main__":
    main()