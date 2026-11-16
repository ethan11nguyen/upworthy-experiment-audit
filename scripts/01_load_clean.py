"""Phase 1: load and clean the Upworthy exploratory packages."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "upworthy-archive-exploratory-packages-03.12.2020.csv"

ID_COLS = {"clickability_test_id": "string", "eyecatcher_id": "string"}
DATE_COLS = ["created_at", "updated_at"]
WINDOW_START = pd.Timestamp("2013-06-24")  # 2013-06-25 minus one day
WINDOW_END = pd.Timestamp("2014-01-12")    # exclusive: end of 2014-01-10 plus one day
TEST = "clickability_test_id"
REQUIRED_COLS = ["created_at", TEST, "headline", "eyecatcher_id", "impressions",
                 "clicks", "winner", "first_place", "significance", "test_week"]
STIMULUS_COLS = ["headline", "eyecatcher_id", "excerpt", "lede", "share_text", "square"]
PROCESSED_FILE = ROOT / "data" / "processed" / "packages_clean.parquet"
LOG_FILE = ROOT / "results" / "cleaning_log.csv"


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_FILE, dtype=ID_COLS, low_memory=False)
    for col in DATE_COLS:
        df[col] = pd.to_datetime(df[col], format="ISO8601")
    return df

def inspect(df: pd.DataFrame) -> None:
    print("shape:", df.shape)
    print("\ndtypes:\n", df.dtypes, sep="")
    print("\nmissing values:\n", df.isna().sum(), sep="")

    idx = df["Unnamed: 0"]
    print("\n'Unnamed: 0': min", idx.min(), "max", idx.max(),
          "unique", idx.is_unique, "increasing", idx.is_monotonic_increasing)

    print("\ncreated_at range:", df["created_at"].min(), "to", df["created_at"].max())
    print("sample created_at values:", df["created_at"].head(3).tolist())

    span = df.groupby("clickability_test_id")["created_at"].agg(["min", "max"])
    spread = span["max"] - span["min"]
    print("\ntests whose packages were created > 1 day apart:", (spread > pd.Timedelta(days=1)).sum())
    print("largest spread within a test:", spread.max())

def flag_tests(df: pd.DataFrame) -> pd.Series:
    """True for each test whose package creation span overlaps the widened window."""
    span = df.groupby("clickability_test_id")["created_at"].agg(["min", "max"])
    return (span["min"] < WINDOW_END) & (span["max"] >= WINDOW_START)


def compare_flag_rules(df: pd.DataFrame) -> None:
    span = df.groupby("clickability_test_id")["created_at"].agg(["min", "max"])
    overlap = flag_tests(df)
    by_start = (span["min"] >= WINDOW_START) & (span["min"] < WINDOW_END)
    exact = (span["min"] < pd.Timestamp("2014-01-11")) & (span["max"] >= pd.Timestamp("2013-06-25"))
    n = len(span)
    print("\nflag rule comparison (tests):")
    print(f"  overlap, widened window:  {overlap.sum()} of {n} ({overlap.mean():.1%})")
    print(f"  start date only, widened: {by_start.sum()}")
    print(f"  overlap, exact window:    {exact.sum()}")
    print(f"  overlap vs start-date disagreements: {(overlap != by_start).sum()}")

def resolve_flag(df: pd.DataFrame) -> pd.Series:
    """Per-test randomization flag: the maintainers' column if present, else the date rule."""
    for col in ["problem", "randomization_imbalace_risk"]:
        if col in df.columns:
            return df.groupby(TEST)[col].max().astype(bool)
    return flag_tests(df)


def drop_tests(df: pd.DataFrame, bad_ids) -> pd.DataFrame:
    return df[~df[TEST].isin(bad_ids)]


def log_step(log: list, name: str, before: pd.DataFrame, after: pd.DataFrame) -> None:
    log.append({
        "step": name,
        "rows_removed": len(before) - len(after),
        "tests_removed": before[TEST].nunique() - after[TEST].nunique(),
        "rows_left": len(after),
        "tests_left": after[TEST].nunique(),
    })


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    assert not missing, f"missing columns: {missing}"

    log = [{"step": "loaded", "rows_removed": 0, "tests_removed": 0,
            "rows_left": len(df), "tests_left": df[TEST].nunique()}]
    flags = resolve_flag(df)

    out = df.drop(columns=["Unnamed: 0"])
    before, out = out, out.drop_duplicates()
    log_step(log, "exact duplicate rows", before, out)

    before, out = out, drop_tests(out, flags[flags].index)
    log_step(log, "randomization window (whole tests)", before, out)

    bad = (out["impressions"].isna() | out["clicks"].isna()
           | (out["impressions"] <= 0) | (out["clicks"] < 0)
           | (out["clicks"] > out["impressions"]))
    before, out = out, drop_tests(out, out.loc[bad, TEST].unique())
    log_step(log, "impossible values (whole tests)", before, out)

    n_arms = out.groupby(TEST)["impressions"].transform("size")
    before, out = out, out[n_arms >= 2]
    log_step(log, "fewer than 2 packages", before, out)

    out = out.copy()
    has_image = out["eyecatcher_id"].notna()
    out["same_headline_image"] = (
        out.duplicated(subset=[TEST, "headline", "eyecatcher_id"], keep=False) & has_image
    )
    out["identical_stimulus"] = (
        out.duplicated(subset=[TEST] + STIMULUS_COLS, keep=False) & has_image
    )
    return out, log

def main() -> None:
    df = load_raw()
    inspect(df)
    compare_flag_rules(df)

    clean_df, log = clean(df)
    log_df = pd.DataFrame(log)
    print("\ncleaning log:\n", log_df.to_string(index=False), sep="")

    assert log_df["rows_left"].iloc[0] - log_df["rows_removed"].sum() == len(clean_df), "row accounting broken"
    assert clean_df.groupby(TEST).size().min() >= 2, "a test has fewer than 2 packages"
    assert not flag_tests(clean_df).any(), "flagged tests remain"

    for flag in ["same_headline_image", "identical_stimulus"]:
        marked = clean_df[flag]
        print(f"{flag}: {marked.sum()} packages in {clean_df.loc[marked, TEST].nunique()} tests")
        
    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(PROCESSED_FILE, index=False)
    log_df.to_csv(LOG_FILE, index=False)
    print("wrote", PROCESSED_FILE.relative_to(ROOT), "and", LOG_FILE.relative_to(ROOT))

if __name__ == "__main__":
    main()