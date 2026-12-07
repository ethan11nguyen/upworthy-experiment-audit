"""Phase 2: describe the structure of the cleaned tests (no CTR comparisons)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CLEAN_FILE = ROOT / "data" / "processed" / "packages_clean.parquet"
DESIGN_FILE = ROOT / "results" / "tests_design.csv"
TEST = "clickability_test_id"
SRM_ALPHA = 0.001


def build_design(df: pd.DataFrame) -> pd.DataFrame:
    """One row per test describing its design."""
    #assert df.groupby(TEST)["test_week"].nunique().max() == 1, "test_week varies within a test"

    design = df.groupby(TEST).agg(
        n_arms=("impressions", "size"),
        impressions=("impressions", "sum"),
        clicks=("clicks", "sum"),
        min_arm_imp=("impressions", "min"),
        max_arm_imp=("impressions", "max"),
        n_headlines=("headline", "nunique"),
        n_images=("eyecatcher_id", "nunique"),
        missing_image=("eyecatcher_id", lambda s: s.isna().any()),
        n_winners=("winner", "sum"),
        created=("created_at", "min"),
        test_week=("test_week", "min"),  # YYYYWW per package; 25 tests span two weeks, keep the earliest
    )
    design["mean_arm_imp"] = design["impressions"] / design["n_arms"]
    design["pooled_ctr"] = design["clicks"] / design["impressions"]

    h, i = design["n_headlines"] > 1, design["n_images"] > 1
    design["varies"] = np.select(
        [design["missing_image"], h & i, h, i],
        ["unknown image", "both", "headline only", "image only"],
        default="neither",
    )
    return design


def summarize(design: pd.DataFrame) -> None:
    print("tests:", len(design))
    cols = ["n_arms", "mean_arm_imp", "min_arm_imp", "pooled_ctr"]
    print("\nper-test design:\n", design[cols].describe().round(4), sep="")
    print("\nwhat each test varied:\n", design["varies"].value_counts(), sep="")
    print("\ndeclared winners per test (2 = 2 or more):\n",
          design["n_winners"].clip(upper=2).value_counts().sort_index(), sep="")
    by_month = design["created"].dt.to_period("M").value_counts().sort_index()
    print(f"\ntests per month: min {by_month.min()}, max {by_month.max()}, across {len(by_month)} months")
    overall = design["clicks"].sum() / design["impressions"].sum()
    print(f"overall: {design['impressions'].sum():,} impressions, CTR {overall:.4f}")

def add_winner_columns(df: pd.DataFrame, design: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(ctr=df["clicks"] / df["impressions"])
    df["is_top"] = df["ctr"] == df.groupby(TEST)["ctr"].transform("max")
    g = df.groupby(TEST)
    design["n_first_place"] = g["first_place"].sum()
    design["n_top"] = g["is_top"].sum()
    design["winner_is_top"] = df[df["winner"]].groupby(TEST)["is_top"].any()
    design["winner_is_first"] = df[df["winner"]].groupby(TEST)["first_place"].any()
    design["first_is_top"] = df[df["first_place"]].groupby(TEST)["is_top"].any()
    return design


def summarize_winners(design: pd.DataFrame) -> None:
    print("\nfirst_place flags per test (2 = 2 or more):\n",
          design["n_first_place"].clip(upper=2).value_counts().sort_index(), sep="")
    print("tests with a tie for top CTR:", (design["n_top"] > 1).sum())

    one = design["n_winners"] == 1
    print(f"\namong {one.sum()} tests with exactly one winner:")
    print(f"  winner is a top-CTR arm:   {design.loc[one, 'winner_is_top'].astype(bool).mean():.1%}")
    print(f"  winner is the first_place: {design.loc[one, 'winner_is_first'].astype(bool).mean():.1%}")
    fp = design["n_first_place"] == 1
    print(f"among {fp.sum()} tests with exactly one first_place:")
    print(f"  first_place is a top-CTR arm: {design.loc[fp, 'first_is_top'].astype(bool).mean():.1%}")

    quarter = design["created"].dt.to_period("Q")
    share = design.groupby(quarter)["n_winners"].apply(lambda s: (s > 0).mean())
    print("\nshare of tests with a declared winner, by quarter:")
    print(share.round(2).to_string())

def add_srm(df: pd.DataFrame, design: pd.DataFrame) -> pd.DataFrame:
    """Chi-square goodness-of-fit of each test's arm impressions against an equal split."""
    p = df.groupby(TEST)["impressions"].apply(lambda s: stats.chisquare(s).pvalue)
    design["srm_p"] = p
    design["srm_flag"] = p < SRM_ALPHA
    return design


def summarize_srm(design: pd.DataFrame) -> None:
    flag = design["srm_flag"]
    print(f"\nSRM (p < {SRM_ALPHA}): {flag.sum()} of {len(design)} tests ({flag.mean():.2%})")
    print(f"  expected by chance if randomization is sound: about {SRM_ALPHA * len(design):.0f}")
    print(f"  share of SRM p-values below 0.05: {(design['srm_p'] < 0.05).mean():.1%} (about 5% if sound)")
    ratio = design["max_arm_imp"] / design["min_arm_imp"]
    print("  largest/smallest arm, all tests:",
          ratio.quantile([0.5, 0.9, 0.99]).round(3).to_dict())
    if flag.any():
        print("  largest/smallest arm, flagged tests:",
              ratio[flag].quantile([0.5, 0.9, 1.0]).round(3).to_dict())
        print("  flagged tests by quarter:",
              design.loc[flag, "created"].dt.to_period("Q").value_counts().sort_index().to_dict())

def main() -> None:
    df = pd.read_parquet(CLEAN_FILE)
    design = build_design(df)
    design = add_winner_columns(df, design)
    design = add_srm(df, design)
    summarize(design)
    summarize_winners(design)
    summarize_srm(design)
    design.to_csv(DESIGN_FILE)
    print("\nwrote", DESIGN_FILE.relative_to(ROOT))


if __name__ == "__main__":
    main()