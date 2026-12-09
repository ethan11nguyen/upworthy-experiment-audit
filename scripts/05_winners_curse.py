"""Phase 5: winner's curse.

5.1 Held-out check: pick the top arm on 80% of each arm's impressions,
    then measure that same arm on the other 20%. 20 seeds.
5.2 Effect spread: DerSimonian-Laird tau2, real data and null twin.
5.3 Funnel plot (apparent lift vs test size, noise-only curve) and output files.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CLEAN_FILE = ROOT / "data" / "processed" / "packages_clean.parquet"
TEST = "clickability_test_id"
SEED = 20261110
SELECT_SHARE = 0.8      # 80% of impressions pick the winner, 20% measure it
N_SEEDS = 20
N_BOOT = 2_000
SUMMARY_FILE = ROOT / "results" / "winners_curse.csv"
TAU_FILE = ROOT / "results" / "tau2.json"
HELDOUT_FIG = ROOT / "figures" / "05_heldout.png"
FUNNEL_FIG = ROOT / "figures" / "05_funnel.png"


def load_phase3():
    """Reuse null_twin() from the Phase 3 script."""
    spec = importlib.util.spec_from_file_location("phase3", ROOT / "scripts" / "03_per_test_tests.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def split_arms(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Split every arm's impressions 80/20; clicks follow without replacement."""
    imps = df["impressions"].to_numpy(dtype=np.int64)
    clicks = df["clicks"].to_numpy(dtype=np.int64)
    n_sel = np.round(imps * SELECT_SHARE).astype(np.int64)
    # Deal n_sel of this arm's impressions into the 80% pile, like cards from a deck:
    # the number of clicks that land there is hypergeometric.
    c_sel = rng.hypergeometric(clicks, imps - clicks, n_sel)
    return pd.DataFrame({TEST: df[TEST].to_numpy(),
                         "n_sel": n_sel, "c_sel": c_sel,
                         "n_hold": imps - n_sel, "c_hold": clicks - c_sel})


def obs_vs_expected(s: pd.DataFrame, n: str, c: str) -> pd.DataFrame:
    """Per test: the top arm's clicks, and the clicks it would get at the rest's CTR."""
    g = s.groupby(TEST, sort=True)
    tot_n, tot_c = g[n].transform("sum"), g[c].transform("sum")
    rest_ctr = (tot_c - s[c]) / (tot_n - s[n])          # pooled other arms of the same test
    top = s["is_top"]
    return pd.DataFrame({"obs": s.loc[top, c].to_numpy(),
                         "exp": (s.loc[top, n] * rest_ctr[top]).to_numpy()},
                        index=s.loc[top, TEST].to_numpy())


def held_out(df: pd.DataFrame, seed_base: list) -> pd.DataFrame:
    """Average, over 20 seeds, each test's observed and expected clicks on both halves."""
    per_seed = []
    for s_i in range(N_SEEDS):
        s = split_arms(df, np.random.default_rng(seed_base + [s_i]))
        ctr_sel = s["c_sel"] / s["n_sel"].where(s["n_sel"] > 0)
        top_idx = ctr_sel.fillna(-1).groupby(s[TEST], sort=True).idxmax()   # picked on the 80% only
        s["is_top"] = s.index.isin(top_idx)
        sel = obs_vs_expected(s, "n_sel", "c_sel").add_prefix("sel_")
        hold = obs_vs_expected(s, "n_hold", "c_hold").add_prefix("hold_")
        per_seed.append(sel.join(hold).assign(seed=s_i))
    both = pd.concat(per_seed)
    both.index.name = TEST
    return both


def pooled_lift(per_test: pd.DataFrame, half: str) -> float:
    """Pooled across tests: observed clicks / expected clicks - 1."""
    return per_test[f"{half}_obs"].sum() / per_test[f"{half}_exp"].sum() - 1


def bootstrap_ci(per_test: pd.DataFrame, half: str, rng) -> tuple:
    """95% CI from resampling whole tests, 2,000 times."""
    obs = per_test[f"{half}_obs"].to_numpy()
    exp = per_test[f"{half}_exp"].to_numpy()
    idx = rng.integers(0, len(obs), size=(N_BOOT, len(obs)))
    lifts = obs[idx].sum(axis=1) / exp[idx].sum(axis=1) - 1
    return tuple(np.percentile(lifts, [2.5, 97.5]))


def report(name: str, both: pd.DataFrame) -> dict:
    per_test = both.groupby(level=0).mean()               # each test's average over the 20 seeds
    by_seed = both.groupby("seed").sum()
    out = {"data": name}
    for half, label in (("sel", "apparent (80%)"), ("hold", "held-out (20%)")):
        lift = pooled_lift(per_test, half)
        lo, hi = bootstrap_ci(per_test, half, np.random.default_rng([SEED, 500]))
        seeds = by_seed[f"{half}_obs"] / by_seed[f"{half}_exp"] - 1
        print(f"  {label:15s} lift {lift:7.1%}   95% CI {lo:6.1%} to {hi:6.1%}"
              f"   (range over seeds {seeds.min():.1%} to {seeds.max():.1%})")
        out.update({f"{half}_lift": lift, f"{half}_lo": lo, f"{half}_hi": hi})
    print(f"  share of apparent lift that holds up: {out['hold_lift'] / out['sel_lift']:.0%}")
    return out


def tau2_dl(df: pd.DataFrame) -> dict:
    """DerSimonian-Laird, pooled within tests: how much do arms' true log-odds really differ?

    Q_i measures how spread out test i's arms are, in units of their noise.
    If no arm truly differed, Q_i would average k_i - 1. The excess over that,
    summed over tests and rescaled by C_i, is the real spread tau2.
    """
    y = np.log((df["clicks"] + 0.5) / (df["impressions"] - df["clicks"] + 0.5))
    w = 1 / (1 / (df["clicks"] + 0.5) + 1 / (df["impressions"] - df["clicks"] + 0.5))
    g = pd.DataFrame({TEST: df[TEST], "w": w, "wy": w * y, "w2": w ** 2}).groupby(TEST, sort=True)
    sums = g[["w", "wy", "w2"]].sum()
    ybar = (sums["wy"] / sums["w"]).reindex(df[TEST]).to_numpy()   # each test's weighted mean
    per_test = pd.DataFrame({
        "Q": (w * (y - ybar) ** 2).groupby(df[TEST], sort=True).sum(),   # observed spread
        "df": g.size() - 1,                                              # spread expected from noise alone
        "C": sums["w"] - sums["w2"] / sums["w"],                         # converts spread to tau2 units
    })
    return per_test


def tau2_from(per_test: pd.DataFrame) -> float:
    return max(0.0, (per_test["Q"].sum() - per_test["df"].sum()) / per_test["C"].sum())


def report_tau2(name: str, df: pd.DataFrame) -> dict:
    per_test = tau2_dl(df)
    tau2 = tau2_from(per_test)
    rng = np.random.default_rng([SEED, 501])
    idx = rng.integers(0, len(per_test), size=(N_BOOT, len(per_test)))
    q, d, c = (per_test[col].to_numpy()[idx].sum(axis=1) for col in ("Q", "df", "C"))
    lo, hi = np.percentile(np.maximum(0, (q - d) / c), [2.5, 97.5])
    print(f"  sum Q = {per_test['Q'].sum():,.0f} vs {per_test['df'].sum():,} expected from noise alone")
    print(f"  tau2 = {tau2:.5f}  (95% CI {lo:.5f} to {hi:.5f})")
    t = np.sqrt(tau2)
    print(f"  tau  = {t:.3f} on log-odds: one typical step of real difference moves a headline's "
          f"true CTR {np.expm1(t):+.1%} (up) or {np.expm1(-t):+.1%} (down) from its test's average")
    return {"data": name, "tau2": tau2, "tau2_lo": lo, "tau2_hi": hi, "tau": np.sqrt(tau2)}


def apparent_lifts(df: pd.DataFrame, phase3) -> pd.DataFrame:
    """Phase 3's top-arm apparent lift and each test's total impressions."""
    rows = []
    for test_id, g in df.groupby(TEST, sort=True):
        clicks = g["clicks"].to_numpy(dtype=np.int64)
        imps = g["impressions"].to_numpy(dtype=np.int64)
        rows.append({TEST: test_id, "impressions": imps.sum(), "n_arms": len(g),
                     "apparent_lift": phase3.top_arm_lift(clicks, imps)[1]})
    return pd.DataFrame(rows).set_index(TEST)


def binned_median(x: pd.Series, y: pd.Series, bins: np.ndarray) -> tuple:
    """Median of y within each size bin, for a smooth line through a cloud of points."""
    b = pd.cut(x, bins)
    med = y.groupby(b, observed=False).median()
    mid = np.sqrt(bins[:-1] * bins[1:])                 # bin centre on a log scale
    keep = y.groupby(b, observed=False).size().to_numpy() >= 20
    return mid[keep], med.to_numpy()[keep]


def save_funnel(real: pd.DataFrame, twin: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(real["impressions"], real["apparent_lift"] * 100, s=4, alpha=0.25,
               color="tab:blue", label="real tests (top arm vs rest)")
    bins = np.logspace(np.log10(real["impressions"].min()), np.log10(real["impressions"].max()), 16)
    for data, color, label in ((real, "tab:blue", "real, median"),
                               (twin, "black", "noise alone (null twin), median")):
        x, y = binned_median(data["impressions"], data["apparent_lift"], bins)
        ax.plot(x, y * 100, color=color, lw=2, label=label)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xscale("log")
    ax.set_ylim(-20, 200)
    ax.set(xlabel="Test size (total impressions, log scale)", ylabel="Apparent lift of top arm (%)",
           title="Apparent lift of the top arm vs test size")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FUNNEL_FIG, dpi=150)
    plt.close(fig)


def save_heldout(rows: list) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(rows))
    for i, (half, label, color) in enumerate((("sel", "apparent (80% that picked it)", "tab:grey"),
                                              ("hold", "held-out (fresh 20%)", "tab:blue"))):
        lift = np.array([r[f"{half}_lift"] for r in rows]) * 100
        err = np.array([[r[f"{half}_lift"] - r[f"{half}_lo"], r[f"{half}_hi"] - r[f"{half}_lift"]]
                        for r in rows]).T * 100
        ax.bar(x + (i - 0.5) * 0.38, lift, 0.38, yerr=err, capsize=3, color=color, label=label)
        for xi, v, e in zip(x, lift, err[1]):
            ax.text(xi + (i - 0.5) * 0.38, v + e + 1, f"{v:.0f}%", ha="center", fontsize=9)
    ax.set_xticks(x, ["real data", "null twin (no real differences)"])
    ax.set(ylabel="Top arm's lift over the rest (%)", title="Winning headlines: apparent vs held-out lift")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HELDOUT_FIG, dpi=150)
    plt.close(fig)


def main() -> None:
    df = pd.read_parquet(CLEAN_FILE).sort_values(TEST, kind="stable").reset_index(drop=True)
    print(f"tests: {df[TEST].nunique()}, arms: {len(df)}")

    phase3 = load_phase3()
    twin = phase3.null_twin(df, np.random.default_rng([SEED, 1]))

    print("\n5.1 held-out check, real data:")
    held = [report("real", held_out(df, [SEED, 51]))]
    print("\n5.1 held-out check, null twin (held-out lift should be ~0):")
    held.append(report("null twin", held_out(twin, [SEED, 52])))

    print("\n5.2 effect spread (DerSimonian-Laird), real data:")
    taus = [report_tau2("real", df)]
    print("\n5.2 effect spread, null twin (tau2 should be ~0):")
    taus.append(report_tau2("null twin", twin))

    print("\n5.3 funnel plot:")
    real_lift, twin_lift = apparent_lifts(df, phase3), apparent_lifts(twin, phase3)
    size = pd.qcut(real_lift["impressions"], 4, labels=["smallest", "small", "large", "largest"])
    table = pd.DataFrame({"real": real_lift.groupby(size, observed=True)["apparent_lift"].median(),
                          "noise alone": twin_lift.groupby(size, observed=True)["apparent_lift"].median()})
    print("  median apparent lift by test size (quarters of tests):")
    print(table.map(lambda v: f"{v:.1%}").to_string())
    save_funnel(real_lift, twin_lift)
    save_heldout(held)

    pd.DataFrame(held).to_csv(SUMMARY_FILE, index=False)
    TAU_FILE.write_text(json.dumps({t["data"]: {k: float(v) for k, v in t.items() if k != "data"}
                                    for t in taus}, indent=2))
    for f in (SUMMARY_FILE, TAU_FILE, HELDOUT_FIG, FUNNEL_FIG):
        print("wrote", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
