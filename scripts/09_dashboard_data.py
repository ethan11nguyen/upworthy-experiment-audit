"""Phase 9: Tableau-ready data for the three-panel dashboard.

No new statistics here. This script only reshapes numbers that Phases 4-6 already
saved in results/ into small "tidy" files: one row per thing Tableau draws.

9.1 Panel 1 (Phase 4): one row per bar  -> dashboard/data/p1_winner_counts.csv
    Panel 2 (Phase 5): one row per dot  -> dashboard/data/p2_winners_curse.csv
    Panel 3 (Phase 6): one row per test -> dashboard/data/p3_min_detectable_lift.csv
    Headline numbers for text boxes     -> dashboard/data/headline_numbers.csv
9.1 checks: every number matches its source file.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "dashboard" / "data"
TEST = "clickability_test_id"
MDE_PLAN = 0.20     # Phase 6 pre-registered lift (odds scale)
CAP = 2.00          # Panel 3 x-axis cap: lifts above 200% go in one "200%+" bar

FAMILY_LABELS = {
    "A: any difference": "Did the headline matter at all? (all tests)",
    "B: declared winner": "Was the editor's declared winner really best?",
    "B-fp: first_place": "Was the tool's first-place arm really best?",
}
STAGES = [("tests", "Tests"),
          ("sig_uncorrected", "p < 0.05, no correction"),
          ("sig_bh", "Still significant after correction (BH)")]


def panel1_winner_counts() -> pd.DataFrame:
    """Phase 4 main rows (subset 'all'), reshaped wide -> long: one row per family x stage."""
    fdr = pd.read_csv(RESULTS / "fdr_summary.csv")
    main = fdr[fdr["subset"] == "all"]
    rows = []
    for _, r in main.iterrows():
        for order, (col, label) in enumerate(STAGES, start=1):
            rows.append({"family": r["family"],
                         "question": FAMILY_LABELS[r["family"]],
                         "is_primary": r["family"] != "B-fp: first_place",
                         "stage_order": order,
                         "stage": label,
                         "count": int(r[col]),
                         "share_of_tests": r[col] / r["tests"]})
    return pd.DataFrame(rows)


def panel2_winners_curse() -> pd.DataFrame:
    """Phase 5 held-out split: apparent (selected) vs held-out lift, real data and null twin."""
    wc = pd.read_csv(RESULTS / "winners_curse.csv")
    rows = []
    for _, r in wc.iterrows():
        for order, (prefix, label) in enumerate((("sel", "Apparent lift (picked on same data)"),
                                                 ("hold", "Held-out lift (fresh 20% of readers)")),
                                                start=1):
            rows.append({"data": "Real Upworthy tests" if r["data"] == "real"
                         else "Null twin (no real differences)",
                         "measure_order": order,
                         "measure": label,
                         "lift_pct": 100 * r[f"{prefix}_lift"],
                         "ci_low_pct": 100 * r[f"{prefix}_lo"],
                         "ci_high_pct": 100 * r[f"{prefix}_hi"]})
    return pd.DataFrame(rows)


def panel3_mde() -> pd.DataFrame:
    """Phase 6: minimum detectable lift at 80% power, one row per test, in percent."""
    p = pd.read_csv(RESULTS / "power.csv")
    # power.csv marks the zero-click test underpowered=False (NaN < 0.8 is False); leave
    # that column out and judge "underpowered" from power_20, which is NaN for that test.
    out = p[[TEST, "n_arms", "mean_arm_imp", "pooled_ctr", "power_20"]].copy()
    out["mde_80_pct"] = 100 * p["mde_80"]
    out["mde_80_capped_pct"] = 100 * p["mde_80"].clip(upper=CAP)
    out["mde_status"] = np.select(
        [p["no_clicks"], p["mde_80"].isna(), p["mde_80"] > CAP],
        ["no clicks (excluded)", "above 1,000% (not found)", "above 200% (capped)"],
        default="ok")
    return out


def headline_numbers(p1: pd.DataFrame, p2: pd.DataFrame, p3: pd.DataFrame) -> pd.DataFrame:
    """The few numbers the dashboard's title and captions quote."""
    b = p1[p1["family"] == "B: declared winner"].set_index("stage")["count"]
    real = p2[p2["data"].str.startswith("Real")].set_index("measure_order")["lift_pct"]
    tau = json.loads((RESULTS / "tau2.json").read_text())["real"]["tau"]
    mde = p3["mde_80_pct"].dropna()
    rows = [
        ("declared_winners", b["Tests"], "Tests with exactly one editor-declared winner"),
        ("winners_supported", b["Still significant after correction (BH)"],
         "Declared winners still significant after BH"),
        ("winners_supported_pct", 100 * b.iloc[2] / b.iloc[0], "Share of declared winners supported (%)"),
        ("apparent_lift_pct", real[1], "Top arm's lift picked on the same data (%)"),
        ("heldout_lift_pct", real[2], "Same arm's lift on held-out readers (%)"),
        ("lift_overstated_pct", 100 * (1 - real[2] / real[1]), "How much the apparent lift was overstated (%)"),
        ("planned_mde_pct", 100 * MDE_PLAN, "Pre-registered lift the power audit uses (%)"),
        ("typical_true_effect_pct", 100 * np.expm1(tau), "Typical true effect, exp(tau) - 1 (%)"),
        ("median_mde_pct", mde.median(), "Median minimum detectable lift at 80% power (%)"),
        ("underpowered_pct", 100 * (p3["power_20"].dropna() < 0.80).mean(),
         "Tests under 80% power at 20% lift, zero-click test excluded (%)"),
    ]
    return pd.DataFrame(rows, columns=["key", "value", "meaning"])


def check(p1, p2, p3, heads) -> None:
    """9.1 checks: reshaped files carry exactly the source numbers."""
    fdr = pd.read_csv(RESULTS / "fdr_summary.csv")
    main = fdr[fdr["subset"] == "all"].set_index("family")
    for (fam, col) in [(f, c) for f in main.index for c, _ in STAGES]:
        label = dict(STAGES)[col]
        got = p1[(p1["family"] == fam) & (p1["stage"] == label)]["count"].item()
        assert got == main.loc[fam, col], (fam, col)
    wc = pd.read_csv(RESULTS / "winners_curse.csv")
    assert np.isclose(p2["lift_pct"].sum(), 100 * (wc["sel_lift"].sum() + wc["hold_lift"].sum()))
    assert (p2["ci_low_pct"] <= p2["lift_pct"]).all() and (p2["lift_pct"] <= p2["ci_high_pct"]).all()
    power = pd.read_csv(RESULTS / "power.csv")
    assert len(p3) == len(power) and p3[TEST].is_unique
    assert np.isclose(p3["mde_80_pct"].median(), 100 * power["mde_80"].median())
    print("Panel 1 (winner counts, subset 'all'):")
    print(p1[["family", "stage", "count", "share_of_tests"]].to_string(index=False))
    print("\nPanel 2 (winner's curse):")
    print(p2[["data", "measure", "lift_pct", "ci_low_pct", "ci_high_pct"]].round(1).to_string(index=False))
    print("\nPanel 3 (minimum detectable lift):")
    print(p3["mde_status"].value_counts().to_string())
    print("\nHeadline numbers:")
    print(heads[["key", "value"]].round(2).to_string(index=False))
    print("\nAll checks passed: dashboard files match results/.")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p1, p2, p3 = panel1_winner_counts(), panel2_winners_curse(), panel3_mde()
    heads = headline_numbers(p1, p2, p3)
    check(p1, p2, p3, heads)
    p1.to_csv(OUT / "p1_winner_counts.csv", index=False)
    p2.to_csv(OUT / "p2_winners_curse.csv", index=False)
    p3.to_csv(OUT / "p3_min_detectable_lift.csv", index=False)
    heads.to_csv(OUT / "headline_numbers.csv", index=False)
    print(f"\nWrote 4 files to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
