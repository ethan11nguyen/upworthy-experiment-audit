"""Phase 4: multiple-testing correction.

4.1 Family A: did the headline make any difference? (BH, BY as robustness)
4.2 Family B / B-fp: was the chosen arm better than the rest? (Fisher, x k, BH)
4.3 Sensitivity rows (no SRM, 2014+), null twin, output files.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PVALUE_FILE = ROOT / "results" / "tests_pvalues.csv"
DESIGN_FILE = ROOT / "results" / "tests_design.csv"
CLEAN_FILE = ROOT / "data" / "processed" / "packages_clean.parquet"
SUMMARY_FILE = ROOT / "results" / "fdr_summary.csv"
TESTS_FILE = ROOT / "results" / "tests_fdr.csv"
FIGURE_FILE = ROOT / "figures" / "04_winner_counts.png"
TEST = "clickability_test_id"
SEED = 20261110
Q = 0.05                                 # BH false discovery rate, from the plan
START_2014 = pd.Timestamp("2014-01-12")  # end of the widened randomization window


def family_a(p: np.ndarray) -> pd.DataFrame:
    """Raw, BH-adjusted and BY-adjusted p-values for every test."""
    return pd.DataFrame({
        "p": p,
        "p_bh": stats.false_discovery_control(p, method="bh"),
        "p_by": stats.false_discovery_control(p, method="by"),
    })


def hand_check_smallest(p: np.ndarray, p_bh: np.ndarray, n: int = 5) -> None:
    """Redo BH by hand and compare with scipy for the n smallest p-values."""
    m = len(p)
    order = np.argsort(p)                              # smallest p first
    raw = p[order] * m / np.arange(1, m + 1)           # step 1: p x m / rank
    adj = np.minimum.accumulate(raw[::-1])[::-1]       # step 2: can't beat a worse-ranked test
    adj = np.minimum(adj, 1)                           # step 3: cap at 1
    table = pd.DataFrame({"rank": np.arange(1, n + 1), "p": p[order][:n],
                          "p*m/rank": raw[:n], "by hand": adj[:n],
                          "scipy": p_bh[order][:n]})
    print(f"\nhand check, {n} smallest p-values:\n{table.to_string(index=False)}")
    print(f"largest difference, all {m} tests: {np.abs(adj - p_bh[order]).max():.1e}")


def family_b(df: pd.DataFrame, flag: str) -> pd.DataFrame:
    """Was the flagged arm better than the other arms pooled? One row per test with exactly one flag."""
    rows = []
    for test_id, g in df.groupby(TEST, sort=True):
        if g[flag].sum() != 1:
            continue                                   # skip tests with 0 or 2+ flagged arms
        pick = g[flag].to_numpy()
        clicks, imps = g["clicks"].to_numpy(), g["impressions"].to_numpy()
        c1, n1 = clicks[pick].sum(), imps[pick].sum()      # the flagged arm
        c0, n0 = clicks[~pick].sum(), imps[~pick].sum()    # all other arms pooled
        table = [[c1, n1 - c1], [c0, n0 - c0]]             # rows: arm; columns: clicks, non-clicks
        p = stats.fisher_exact(table, alternative="greater").pvalue   # one-sided: "better?"
        k = len(g)
        rows.append({TEST: test_id, "n_arms": k, "p_fisher": p,
                     "p_x_k": min(p * k, 1.0)})            # cost of the editor picking 1 of k
    out = pd.DataFrame(rows).set_index(TEST)
    out["p_bh"] = stats.false_discovery_control(out["p_x_k"], method="bh")
    return out


def summary_row(family: str, subset: str, p_raw: pd.Series, p_test: pd.Series) -> dict:
    """Counts for one family on one subset. BH and BY are redone on just that subset."""
    bh = stats.false_discovery_control(p_test, method="bh")
    by = stats.false_discovery_control(p_test, method="by")
    return {"family": family, "subset": subset, "tests": len(p_test),
            "sig_uncorrected": int((p_raw < Q).sum()),
            "sig_bh": int((bh < Q).sum()), "share_bh": (bh < Q).mean(),
            "sig_by": int((by < Q).sum())}


def load_phase3():
    """Import the Phase 3 script so the null twin uses the exact same code and seeds."""
    spec = importlib.util.spec_from_file_location("phase3", ROOT / "scripts" / "03_per_test_tests.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_figure(summary: pd.DataFrame) -> None:
    full = summary[summary["subset"] == "all"].set_index("family").iloc[::-1]
    bars = [("tests", "tests", "#c9c9c9"),
            ("sig_uncorrected", "p < 0.05, uncorrected", "#8fb3d9"),
            ("sig_bh", "supported after correction (BH)", "#1f4e79")]
    y = np.arange(len(full))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (col, label, color) in enumerate(bars):
        pos = y + (1 - i) * 0.27
        ax.barh(pos, full[col], height=0.25, color=color, label=label)
        for yy, v in zip(pos, full[col]):
            ax.text(v + 30, yy, f"{v:,}", va="center", fontsize=8)
    ax.set_yticks(y, full.index)
    ax.set(xlabel="Tests", title="How many results survive multiple-testing correction")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_FILE, dpi=150)
    plt.close(fig)


def main() -> None:
    # 4.1 Family A
    tests = pd.read_csv(PVALUE_FILE, index_col=TEST)
    a = family_a(tests["p_omnibus"].to_numpy())
    n_raw, n_bh, n_by = [(a[c] < Q).sum() for c in ("p", "p_bh", "p_by")]
    print(f"Family A ({len(a)} tests): did the headline make any difference?")
    print(f"  significant uncorrected (p < 0.05): {n_raw}")
    print(f"  significant after BH (q = 0.05):    {n_bh}")
    print(f"  significant after BY (robustness):  {n_by}")
    print(f"  BY <= BH <= uncorrected: {n_by <= n_bh <= n_raw}")
    hand_check_smallest(a["p"].to_numpy(), a["p_bh"].to_numpy())

    # 4.2 Family B and B-fp
    df = pd.read_parquet(CLEAN_FILE)
    b = family_b(df, "winner")
    bfp = family_b(df, "first_place")

    # 4.3 Sensitivity rows: same per-test p-values, BH redone on each subset
    design = pd.read_csv(DESIGN_FILE, index_col=TEST, parse_dates=["created"])
    subsets = {"all": design.index,
               "no SRM flag": design.index[~design["srm_flag"]],
               "from 2014-01-12": design.index[design["created"] >= START_2014]}
    rows = []
    for name, keep in subsets.items():
        p = tests.loc[tests.index.intersection(keep), "p_omnibus"]
        rows.append(summary_row("A: any difference", name, p, p))
        for family, fam in (("B: declared winner", b), ("B-fp: first_place", bfp)):
            f = fam.loc[fam.index.intersection(keep)]
            rows.append(summary_row(family, name, f["p_fisher"], f["p_x_k"]))

    # Null twin: clicks redrawn with no real differences; every family should find ~0
    phase3 = load_phase3()
    twin = phase3.null_twin(df, np.random.default_rng([SEED, 1]))
    twin_p = phase3.run_all(twin, np.random.default_rng([SEED, 2]))["p_omnibus"]
    rows.append(summary_row("A: any difference", "null twin", twin_p, twin_p))
    for family, flag in (("B: declared winner", "winner"), ("B-fp: first_place", "first_place")):
        f = family_b(twin, flag)
        rows.append(summary_row(family, "null twin", f["p_fisher"], f["p_x_k"]))

    summary = pd.DataFrame(rows)
    print("\nsummary (BH redone within each subset):")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.1%}"))

    # Outputs
    per_test = (tests[["n_arms", "p_omnibus"]]
                .assign(p_bh=a["p_bh"].to_numpy(), p_by=a["p_by"].to_numpy(),
                        srm_flag=design["srm_flag"], from_2014=design["created"] >= START_2014)
                .join(b[["p_fisher", "p_x_k", "p_bh"]].add_prefix("winner_"))
                .join(bfp[["p_fisher", "p_x_k", "p_bh"]].add_prefix("fp_")))
    summary.to_csv(SUMMARY_FILE, index=False)
    per_test.to_csv(TESTS_FILE)
    save_figure(summary)
    for path in (SUMMARY_FILE, TESTS_FILE, FIGURE_FILE):
        print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
