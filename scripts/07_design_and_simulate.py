"""Phase 7: protocol comparison by simulation.

7.1 Build the simulated world: 20,000 stories, each copying a real test's design
    (number of arms, impressions per arm, baseline CTR). Each arm gets a TRUE
    effect on the log-odds scale drawn from N(0, tau2), with tau2 from Phase 5
    (generator G1). Clicks are drawn from those true CTRs.
    Checks: the simulator gives back the tau2 we put in, and fake data looks
    like the real data (apparent top-arm lift, share of omnibus p < 0.05).
    All-null world (tau2 = 0) for the done-when check.
7.2 Protocols P0, P1, P4 on the same stories and the same total impressions,
    and their metrics (gain, claims, false claims, reported vs true lift).
7.3 Three seeds, done-when checks, outputs.           (next step)

Inputs come only from results/ (design table, tau2.json, Phase 3 p-values for the
"does it look real" comparison). No raw data needed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2, hypergeom, norm

ROOT = Path(__file__).resolve().parents[1]
DESIGN_FILE = ROOT / "results" / "tests_design.csv"
TAU_FILE = ROOT / "results" / "tau2.json"
PVAL_FILE = ROOT / "results" / "tests_pvalues.csv"
TEST = "clickability_test_id"
SEED = 20261110
N_STORIES = 20_000      # pre-registered: stories per run
Q = 0.05                # BH false discovery rate
P_TOP = 0.728           # Deviations 2026-11-16: editor picks the top arm this often
MDE = 0.20              # P4 is powered for a 20% lift (odds scale, as in Phase 6)
POWER = 0.80
ALPHA = 0.05            # two-sided, for P4's sample size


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
    return arms[["story", TEST, "arm", "imp", "pooled_ctr", "true_ctr", "clicks"]]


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


# ---------- 7.2 protocols

def family_b_p(c1, n1, c0, n0, k) -> np.ndarray:
    """Phase 4's winner test, vectorised: one-sided Fisher exact (pick vs pooled rest), x k, capped at 1.

    One-sided Fisher p = P(pick gets >= c1 of all clicks | totals fixed), a hypergeometric tail.
    """
    p = hypergeom.sf(c1 - 1, n1 + n0, c1 + c0, n1)
    return np.minimum(p * k, 1.0)


def bh_claims(p: np.ndarray) -> np.ndarray:
    """True where BH at q = 0.05 keeps the claim, across the whole batch of stories."""
    if len(p) == 0:
        return np.zeros(0, bool)
    return stats.false_discovery_control(p, method="bh") <= Q


def logit(x):
    return np.log(x / (1 - x))


def summarise(arms: pd.DataFrame, pick: pd.Series, in_test: pd.Series, claim: pd.Series,
              reported: pd.Series) -> dict:
    """Metrics for one protocol. pick = published arm per story (index = story).

    in_test : the arms that were in that story's test (all arms for P0/P1, two for P4)
    claim   : did the protocol declare a winner?
    reported: lift the protocol would report for its claim (observed, exp(log-odds diff) - 1)
    """
    true = arms.set_index(["story", "arm"])["true_ctr"]
    story_mean = arms.groupby("story")["true_ctr"].mean()           # what a random pick gets on average
    picked = true.loc[list(zip(pick.index, pick.values))].to_numpy()
    gain = picked - story_mean.to_numpy()                            # true CTR gain per story

    # False claim: published arm's true CTR <= true mean CTR of the other arms in its test.
    t = arms[in_test.to_numpy()]
    s_sum = t.groupby("story")["true_ctr"].sum()
    s_n = t.groupby("story").size()
    rest_mean = ((s_sum - picked) / (s_n - 1)).to_numpy()
    false = picked <= rest_mean * (1 + 1e-9)      # tolerance: equal CTRs can differ by rounding
    true_lift = np.exp(logit(picked) - logit(rest_mean)) - 1

    c = claim.to_numpy()
    n = len(gain)
    return {
        "gain_per_10k": gain.mean() * 1e4,                         # extra clicks per 10,000 impressions
        "gain_se": gain.std(ddof=1) / np.sqrt(n) * 1e4,
        "gain_rel": gain.sum() / story_mean.sum(),                 # vs publishing a random arm
        "claims_per_1000": c.mean() * 1000,
        "false_claim_rate": false[c].mean() if c.any() else np.nan,
        "false_claim_se": np.sqrt(false[c].mean() * (1 - false[c].mean()) / c.sum()) if c.any() else np.nan,
        "reported_lift": reported.to_numpy()[c].mean() if c.any() else np.nan,
        "true_lift": true_lift[c].mean() if c.any() else np.nan,
    }


def observed_lift(c1, n1, c0, n0):
    y1 = np.log((c1 + 0.5) / (n1 - c1 + 0.5))
    y0 = np.log((c0 + 0.5) / (n0 - c0 + 0.5))
    return np.exp(y1 - y0) - 1


def run_p0_p1(arms: pd.DataFrame, rng) -> tuple:
    """P0: real design, editor publishes the top arm with prob 0.728, else a random other arm.
    Every pick is a claim. P1: same pick, claimed only if the Phase 4 test + BH supports it."""
    a = arms.assign(ctr=arms["clicks"] / arms["imp"])
    k = a.groupby("story").size()
    top = (a.sort_values(["story", "ctr", "arm"], ascending=[True, False, True])
             .groupby("story")["arm"].first())
    other = np.floor(rng.random(len(k)) * (k.to_numpy() - 1)).astype(int)   # random non-top arm
    other = other + (other >= top.to_numpy())
    use_top = rng.random(len(k)) < P_TOP
    pick = pd.Series(np.where(use_top, top.to_numpy(), other), index=k.index)

    is_pick = a["arm"].to_numpy() == pick.loc[a["story"]].to_numpy()
    tot = a.groupby("story")[["imp", "clicks"]].sum()
    pk = a[is_pick].set_index("story")[["imp", "clicks"]]
    c1, n1 = pk["clicks"], pk["imp"]
    c0, n0 = tot["clicks"] - c1, tot["imp"] - n1
    reported = observed_lift(c1, n1, c0, n0)
    in_test = pd.Series(True, index=a.index)

    p0 = summarise(arms, pick, in_test, pd.Series(True, index=k.index), reported)
    claim1 = pd.Series(bh_claims(family_b_p(c1, n1, c0, n0, k).to_numpy()), index=k.index)
    p1 = summarise(arms, pick, in_test, claim1, reported)
    return p0, p1


def n_per_arm(p) -> np.ndarray:
    """Impressions per arm for 80% power at a 20% odds lift, two-sided 0.05 (log-odds z-test)."""
    odds_b = p / (1 - p) * (1 + MDE)
    p_b = odds_b / (1 + odds_b)
    z = norm.ppf(1 - ALPHA / 2) + norm.ppf(POWER)
    return np.ceil(z ** 2 * (1 / (p * (1 - p)) + 1 / (p_b * (1 - p_b))) / np.log1p(MDE) ** 2).astype(int)


def run_p4(arms: pd.DataFrame, rng) -> tuple:
    """P4: 2 arms per tested story at the per-arm n for a 20% MDE. Stories are tested in
    (already random) story order until the budget, the same total impressions P0 used,
    runs out. Tested: publish the arm that did better; claim only if the Phase 4 test + BH
    (across the tested stories) supports it. Untested: publish a random arm, no claim."""
    budget = arms["imp"].sum()
    n = n_per_arm(arms.groupby("story")["pooled_ctr"].first().to_numpy())   # from the design, not the truth
    cost = 2 * n
    tested = np.cumsum(cost) <= budget                                  # in story order
    k = arms.groupby("story").size().to_numpy()

    # two random arms per tested story; one random arm per untested story
    a1 = np.floor(rng.random(len(k)) * k).astype(int)
    a2 = np.floor(rng.random(len(k)) * (k - 1)).astype(int)
    a2 = a2 + (a2 >= a1)
    true = arms.set_index(["story", "arm"])["true_ctr"]
    sid = np.arange(len(k))
    t1 = true.loc[list(zip(sid, a1))].to_numpy()
    t2 = true.loc[list(zip(sid, a2))].to_numpy()
    nn = n
    c1 = rng.binomial(nn, t1)
    c2 = rng.binomial(nn, t2)

    first_wins = c1 >= c2                                    # ties go to the first (random) arm
    pick = np.where(tested, np.where(first_wins, a1, a2), a1)
    cw, cl = np.where(first_wins, c1, c2), np.where(first_wins, c2, c1)
    claim = np.zeros(len(k), bool)
    claim[tested] = bh_claims(family_b_p(cw[tested], nn[tested], cl[tested], nn[tested], 2))
    reported = observed_lift(cw, nn, cl, nn)

    in_test = np.zeros(len(arms), bool)
    s, ar = arms["story"].to_numpy(), arms["arm"].to_numpy()
    in_test |= tested[s] & ((ar == a1[s]) | (ar == a2[s]))
    in_test |= ~tested[s]                                    # untested: no claims, so unused
    out = summarise(arms, pd.Series(pick, index=sid), pd.Series(in_test),
                    pd.Series(claim, index=sid), pd.Series(reported, index=sid))
    out["stories_tested"] = tested.mean()
    out["budget_used"] = cost[tested].sum() / budget
    return out


def check_fisher(arms: pd.DataFrame) -> float:
    """Vectorised Fisher vs scipy.fisher_exact on 200 stories (top arm vs rest)."""
    a = arms[arms["story"] < 200]
    tot = a.groupby("story")[["imp", "clicks"]].sum()
    pk = a[a["arm"] == 0].set_index("story")[["imp", "clicks"]]
    c1, n1, c0, n0 = pk["clicks"], pk["imp"], tot["clicks"] - pk["clicks"], tot["imp"] - pk["imp"]
    fast = hypergeom.sf(c1 - 1, n1 + n0, c1 + c0, n1)
    slow = [stats.fisher_exact([[x1, m1 - x1], [x0, m0 - x0]], alternative="greater").pvalue
            for x1, m1, x0, m0 in zip(c1, n1, c0, n0)]
    return np.abs(fast - np.array(slow)).max()


def step_7_2(seed: int = 0, verbose: bool = True) -> pd.DataFrame:
    designs = load_designs()
    tau2 = json.loads(TAU_FILE.read_text())["real"]["tau2"]
    rows = []
    for world, t2, sub in [("G1", tau2, 71), ("all-null", 0.0, 72)]:
        arms = make_stories(designs, t2, np.random.default_rng([SEED, sub, seed]))
        if world == "G1" and seed == 0:
            print(f"7.2  Fisher check (fast vs scipy, 200 stories): max diff {check_fisher(arms):.1e}")
            p = 0.0152
            print(f"     P4 n per arm at CTR 1.52%: {n_per_arm(np.array([p]))[0]:,} "
                  f"(Phase 6 power there: {power_check(p, n_per_arm(np.array([p]))[0]):.3f})")
        rng = np.random.default_rng([SEED, sub + 10, seed])
        p0, p1 = run_p0_p1(arms, rng)
        p4 = run_p4(arms, rng)
        for name, r in [("P0", p0), ("P1", p1), ("P4", p4)]:
            rows.append({"seed": seed, "world": world, "protocol": name, **r})
    out = pd.DataFrame(rows)
    if verbose:
        show = out.copy()
        print()
        for world, g in show.groupby("world", sort=False):
            print(f"world = {world}")
            print(f"{'':<4}{'gain/10k imp':>13}{'(SE)':>7}{'gain %':>8}{'claims/1000':>12}"
                  f"{'false claims':>13}{'reported lift':>14}{'true lift':>10}")
            for _, r in g.iterrows():
                print(f"{r.protocol:<4}{r.gain_per_10k:>13.2f}{r.gain_se:>7.2f}{r.gain_rel:>8.1%}"
                      f"{r.claims_per_1000:>12.1f}{r.false_claim_rate:>13.1%}"
                      f"{r.reported_lift:>14.1%}{r.true_lift:>10.1%}")
            p4 = g[g.protocol == "P4"].iloc[0]
            print(f"     P4 tested {p4.stories_tested:.1%} of stories, used {p4.budget_used:.1%} of the budget\n")
    return out


def power_check(p, n):
    """Phase 6's power formula (copied), to confirm P4's n gives ~80%."""
    def v(n, p):
        return 1 / (n * p + 0.5) + 1 / (n * (1 - p) + 0.5)
    odds_b = p / (1 - p) * (1 + MDE)
    p_b = odds_b / (1 + odds_b)
    se = np.sqrt(v(n, p) + v(n, p_b))
    z = norm.ppf(1 - ALPHA / 2)
    d = np.log1p(MDE)
    return norm.sf(z - d / se) + norm.cdf(-z - d / se)


if __name__ == "__main__":
    step_7_1()
    print()
    step_7_2()
