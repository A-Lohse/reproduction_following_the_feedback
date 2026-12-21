#!/usr/bin/env python3
"""Construct the stacked post–topic analysis dataset for the regression models.

Merge parliamentary Facebook posts with classifier-assigned topics, select
substantive posts and eligible politicians, calculate lagged feedback/attention
measures, and create one binary outcome per substantive topic for each post.
All three engagement measures (likes, comments, shares) are exported.

Default output: data/stacked_models.csv
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TOP_COLS = [str(x) for x in range(15)]
ALL_TOP_COLS = [str(x) for x in range(16)]
FEEDBACKS = ("likes_log", "comments_log", "shares_log")
SMOOTH = 0.0001


def _require_columns(df: pd.DataFrame, cols: list[str], filename: str) -> None:
    missing = sorted(set(cols) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns in {filename}: {missing}")


def other_politician_shares(df: pd.DataFrame) -> np.ndarray:
    """Seven-day topic shares using a timestamp-safe prefix-sum calculation.

    Uses cumulative sums and binary searches. Timestamp values and the
    seven-day window are explicitly represented in nanoseconds to avoid unit
    mismatches when Parquet timestamps have millisecond/microsecond precision.

    The window is [date - 7 days, date), excluding the focal MP. Each topic
    receives a 0.0001 pseudocount before normalization. Topic 15 is excluded.
    """
    times_s = pd.to_datetime(df["date"], utc=True)
    # Convert timestamps to nanoseconds before using integer arithmetic.
    times_ns = times_s.dt.as_unit("ns").astype("int64").to_numpy()
    valid = times_s.notna().to_numpy()
    names = df["Navn"].to_numpy()
    # Missing topic indicators contribute zero to the cumulative counts.
    topic_vals = np.nan_to_num(
        df[TOP_COLS].to_numpy(dtype=np.float64), nan=0.0, copy=True
    )
    result = np.full((len(df), len(TOP_COLS)), np.nan, dtype=np.float64)
    seven_days_ns = pd.Timedelta(days=7).value

    for name in pd.unique(names):
        own = np.flatnonzero((names == name) & valid)
        if len(own) == 0:
            continue
        others = np.flatnonzero((names != name) & valid)
        if len(others) > 0:
            sorted_others = others[np.argsort(times_ns[others], kind="mergesort")]
            other_times = times_ns[sorted_others]
            prefix = np.concatenate(
                [np.zeros((1, len(TOP_COLS)), dtype=np.float64),
                 np.cumsum(topic_vals[sorted_others], axis=0)], axis=0
            )
            left = np.searchsorted(
                other_times, times_ns[own] - seven_days_ns, side="left"
            )
            right = np.searchsorted(other_times, times_ns[own], side="left")
            counts = prefix[right] - prefix[left]
        else:
            counts = np.zeros((len(own), len(TOP_COLS)), dtype=np.float64)
        counts += SMOOTH
        result[own] = counts / counts.sum(axis=1, keepdims=True)
    return result


def load_posts(posts_path: Path, topics_path: Path) -> pd.DataFrame:
    print(f"Reading post-level data: {posts_path}")
    posts = pd.read_parquet(posts_path)
    _require_columns(
        posts,
        ["id", "date", "created_time", "in_parliament", "Navn",
         "likes", "comments", "shares"],
        str(posts_path),
    )
    # Deduplicate, apply the observation-period restriction, and retain MPs.
    posts = posts.drop_duplicates(subset=["id"], keep="first")
    posts = posts.loc[posts["date"] >= pd.Timestamp("2011-01-01")]
    posts = posts.loc[posts["in_parliament"]].copy()

    print(f"Reading classifier output: {topics_path}")
    topics = pd.read_csv(topics_path, index_col=0)
    if topics.shape[1] != 17:
        raise ValueError(
            f"{topics_path.name}: expected 17 columns after removing the CSV "
            f"index (16 topic predictions + post id), got {topics.shape[1]}. "
            "Topic columns are assigned by their position in the input file."
        )
    topics.columns = ALL_TOP_COLS + ["id"]  # Positional schema: 16 topic scores + post ID.
    posts = posts.merge(topics, on="id", how="inner")
    print(f"After merging topic predictions: {len(posts):,} posts")

    # Topic labels 0–14 are substantive; label 15 is "Non Topical".
    # Restrict the dataset BEFORE selecting active politicians, calculating
    # rolling history, or measuring popularity among other politicians.
    # Thus "previous ten posts" means previous ten *substantive* posts.
    substantive = posts[TOP_COLS].fillna(0).gt(0).any(axis=1)
    n_excluded = int((~substantive).sum())
    posts = posts.loc[substantive].copy()
    print(
        f"Excluded {n_excluded:,} non-substantive posts immediately after merge; "
        f"retained {len(posts):,} substantive posts"
    )

    date_index = pd.DatetimeIndex(posts["created_time"])
    min_month = date_index.min().month
    min_year = date_index.min().year
    posts["year_month"] = (
        (date_index.year - min_year) * 12 + date_index.month - min_month
    )
    posts["year"] = posts["created_time"].dt.year

    # At least 10 substantive posts in >=4 separate years, per MP.
    counts_per_year = posts.groupby(["Navn", "year"]).size() >= 10
    keep = counts_per_year.groupby("Navn").sum() >= 4
    names_to_keep = list(keep.index[keep])
    posts = posts.loc[posts["Navn"].isin(names_to_keep)]
    print(f"Politicians meeting the activity threshold: {posts['Navn'].nunique()}")
    # Preserve the assigned index while sorting; downstream rolling arrays are
    # aligned to the resulting within-politician chronological row order.
    posts.reset_index(inplace=True)
    posts.sort_values(["Navn", "date"], inplace=True)
    for col in ("likes", "comments", "shares"):
        posts[f"{col}_log"] = np.log(posts[col] + 1)
    return posts


def build_measures(posts: pd.DataFrame) -> pd.DataFrame:
    # Other politicians' substantive topic shares in the preceding seven days.
    other_cols = [f"top_share_{t}" for t in TOP_COLS]
    posts["date_shift"] = posts["date"] - pd.Timedelta(days=7)
    print(f"Date column dtype: {posts['date'].dtype}")

    shares = other_politician_shares(posts)
    posts[other_cols] = shares

    # Previous ten posts only: groupwise shift(1) excludes current/future posts.
    own_cols = [f"own_top_share_{t}" for t in TOP_COLS]
    rolling_own = posts.groupby("Navn")[TOP_COLS].rolling(window=10).sum().values
    # Share of the preceding TEN posts addressing each topic (not the share
    # of topic labels). Keep multilabel posts: shares need not sum to one.
    # Shift within politician to exclude the current post.
    own_shares = pd.DataFrame(rolling_own, index=posts.index, columns=own_cols) / 10.0
    posts[own_cols] = own_shares.groupby(posts["Navn"], sort=False).shift(1)

    # Conditional mean log engagement in the last ten posts:
    #   mean_i = sum(1[topic i] * log(1 + feedback)) / count(topic i).
    # The denominator includes only posts that mention the given topic.
    # Topic means are undefined (NaN) if a topic was not mentioned in the window.
    # Compare the focal mean to the equally weighted mean of OTHER topics that
    # actually appeared, never to zero-imputed means of absent other topics.
    # Conventions: an unmentioned focal topic has a reference value of zero;
    # when no OTHER topic was mentioned, relative feedback advantage is zero
    # because no observed alternative exists. Incomplete windows stay NaN.
    rolling_topic_counts = (
        posts.groupby("Navn")[TOP_COLS].rolling(window=10).sum()
    )
    for feedback in FEEDBACKS:
        print(f"Creating conditional feedback advantage: {feedback}")
        topic_feedback = pd.DataFrame(
            {t: posts[t] * posts[feedback] for t in TOP_COLS}, index=posts.index
        )
        topic_feedback["Navn"] = posts["Navn"]
        rolling_feedback_sums = (
            topic_feedback.groupby("Navn")[TOP_COLS]
            .rolling(window=10).sum()
        )
        conditional_means = rolling_feedback_sums.div(
            rolling_topic_counts.replace(0, np.nan)
        )
        # Absent topics remain NaN here; pandas mean() ignores them.
        # An incomplete ten-post window is missing. With a complete window but
        # no other observed topic, define the relative advantage as zero.
        complete_window = rolling_topic_counts[TOP_COLS[0]].notna()
        delta_cols = [f"delta_{t}_{feedback}" for t in TOP_COLS]
        deltas = pd.DataFrame(index=conditional_means.index)
        for t in TOP_COLS:
            other_mean = conditional_means[
                [c for c in TOP_COLS if c != t]
            ].mean(axis=1)  # only other topics actually mentioned
            focal_mean = conditional_means[t].fillna(0.0)
            delta = (focal_mean - other_mean).where(other_mean.notna(), 0.0)
            deltas[f"delta_{t}_{feedback}"] = delta.where(complete_window)
        # At post t, use only observations from posts t-10 through t-1.
        deltas = deltas.groupby(level="Navn", sort=False).shift(1)
        posts[delta_cols] = deltas.values

    # Exclude observations without the required historical measures.
    other_idx = posts.loc[posts["top_share_0"].isna()].index
    own_idx = posts.loc[posts["own_top_share_0"].isna()].index
    delta_idx = posts.loc[posts["delta_0_shares_log"].isna()].index
    idx_to_remove = set(other_idx).union(set(delta_idx))
    print(
        f"Missing rows (other/own/feedback): "
        f"{len(other_idx)}/{len(own_idx)}/{len(delta_idx)}; "
        f"union removed: {len(idx_to_remove)}"
    )
    posts = posts.loc[~posts.index.isin(list(idx_to_remove))]

    return posts


def recent_top_half_indicator(
    posts: pd.DataFrame, engagement_col: str = "likes", window: int = 20
) -> np.ndarray:
    """Indicator that topic appears in a top-50% post among previous window posts.

    For early posts, k = ceil(number_of_prior_eligible_posts / 2).
    The first post, with no feedback history, has all zeros. Missing engagement
    is excluded from the ranking, not treated as zero. Ties are broken by
    chronological order (earlier post first). A post may mark multiple topics.

    The supplied posts MUST be ordered by politician and ascending timestamp.
    """
    if window < 2:
        raise ValueError("Window must be >= 2")
    if engagement_col not in posts.columns:
        raise ValueError(f"Missing engagement column {engagement_col!r}")
    for col in ["Navn", "date", *TOP_COLS]:
        if col not in posts.columns:
            raise ValueError(f"Missing required column {col!r}")

    for _, grp in posts.groupby("Navn", sort=False):
        if not pd.DatetimeIndex(grp["date"]).is_monotonic_increasing:
            raise ValueError("Posts must be sorted chronologically within politician")

    topic_mat = posts[TOP_COLS].fillna(0).to_numpy(dtype=np.float64) > 0
    engagements = pd.to_numeric(posts[engagement_col], errors="coerce").to_numpy(dtype=float)
    flags = np.zeros((len(posts), len(TOP_COLS)), dtype=np.uint8)
    # groupby.indices returns integer row positions, not index labels.
    for name, positions in posts.groupby("Navn", sort=False).indices.items():
        positions = np.asarray(positions)
        vals = engagements[positions]
        labels = topic_mat[positions]
        for j in range(len(positions)):
            earliest = max(0, j - window)
            prior = np.arange(earliest, j)
            prior = prior[np.isfinite(vals[prior])]
            if not len(prior):
                continue
            top_n = math.ceil(len(prior) / 2)
            # Stable sort gives deterministic behavior under ties; paper leaves
            # the tie-breaking method unspecified.
            ranked = prior[np.argsort(-vals[prior], kind="stable")]
            flags[positions[j]] = labels[ranked[:top_n]].any(axis=0).astype(np.uint8)
    return flags


def make_stacked(
    analysis: pd.DataFrame,
    flags_by_post_id: pd.DataFrame,
    feedback: str = "likes_log",
    period: str = "all",
    max_posts: int | None = None,
    seed: int = 2026,
) -> tuple[pd.DataFrame, dict]:
    """Create exactly 15 binary topic outcomes for every retained substantive post."""
    if analysis["id"].duplicated().any():
        raise ValueError("Post id is not unique after preparation")
    if flags_by_post_id["id"].duplicated().any():
        raise ValueError("Post id is not unique before history-based exclusions")

    delta_cols = [f"delta_{t}_{feedback}" for t in TOP_COLS]
    own_cols = [f"own_top_share_{t}" for t in TOP_COLS]
    other_cols = [f"top_share_{t}" for t in TOP_COLS]
    needed = ["id", "Navn", "created_time", "year_month", *TOP_COLS,
              *delta_cols, *own_cols, *other_cols]
    missing = sorted(set(needed).difference(analysis.columns))
    if missing:
        raise ValueError(f"Missing analysis columns: {missing}")
    h_cols = [f"engaging_{t}" for t in TOP_COLS]
    all_h_cols = [f"engaging_{t}_{kind}" for kind in ("likes", "comments", "shares") for t in TOP_COLS]
    work = analysis.merge(
        flags_by_post_id[["id", *h_cols, *all_h_cols]],
        on="id", how="left", validate="one_to_one", sort=False,
    )
    if work[h_cols + all_h_cols].isna().any().any():
        raise ValueError("Some analysis posts are missing the top-half engagement indicator")

    # Already substantive-only: load_posts() filtered BEFORE all histories.

    if period != "all":
        t = pd.to_datetime(work["created_time"], utc=True)
        c2015 = (t >= pd.Timestamp("2015-05-27", tz="UTC")) & (t < pd.Timestamp("2015-06-19", tz="UTC"))
        c2011 = (t >= pd.Timestamp("2011-08-26", tz="UTC")) & (t < pd.Timestamp("2011-09-16", tz="UTC"))
        if period == "campaign2015":
            work = work.loc[c2015].copy()
        elif period == "campaigns":
            work = work.loc[c2015 | c2011].copy()
        else:
            raise ValueError(f"Unrecognized period: {period}")

    if max_posts is not None and max_posts < len(work):
        if max_posts < 1:
            raise ValueError("max_posts must be positive")
        # For a quick smoke test, sample across the full dataset, not just
        # the first politician in the sorted file. Histories were prepared first.
        work = work.sample(n=max_posts, replace=False, random_state=seed).copy()

    if work.empty:
        raise ValueError("The chosen analysis sample is empty")
    work = work.reset_index(drop=True)
    arrays = {
        "y": work[TOP_COLS].to_numpy(dtype=np.float64),
        # General-purpose aliases selected by --feedback and --engagement.
        "feedback_advantage": work[delta_cols].to_numpy(dtype=np.float64),
        "engaging_issue": work[h_cols].to_numpy(dtype=np.float64),
        "own_topic_share": work[own_cols].to_numpy(dtype=np.float64),
        "other_topic_share": work[other_cols].to_numpy(dtype=np.float64),
    }
    # Script 02 uses the three distinct variants instead of the aliases.
    for kind in ("likes", "comments", "shares"):
        arrays[f"feedback_advantage_{kind}"] = work[
            [f"delta_{t}_{kind}_log" for t in TOP_COLS]
        ].to_numpy(dtype=np.float64)
        arrays[f"engaging_issue_{kind}"] = work[
            [f"engaging_{t}_{kind}" for t in TOP_COLS]
        ].to_numpy(dtype=np.float64)

    # Campaign periods for the 2011 and 2015 parliamentary elections.
    # Determine period membership after constructing all historical measures.
    t = pd.to_datetime(work["created_time"], utc=True)
    election = (
        ((t >= pd.Timestamp("2011-08-26", tz="UTC")) &
         (t < pd.Timestamp("2011-09-16", tz="UTC"))) |
        ((t >= pd.Timestamp("2015-05-27", tz="UTC")) &
         (t < pd.Timestamp("2015-06-19", tz="UTC")))
    ).to_numpy(dtype=np.int8)
    for name, arr in arrays.items():
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} has missing/nonfinite values; stopping instead of dropping rows")
    if not np.isin(arrays["y"], [0, 1]).all():
        raise ValueError("Topic outcome values are not exclusively 0 or 1")
    if not np.isin(arrays["engaging_issue"], [0, 1]).all():
        raise ValueError("Engaging issue values are not exclusively 0 or 1")

    n, k = arrays["y"].shape
    if k != 15:
        raise AssertionError("Expected 15 substantive topics")
    politician_codes = pd.factorize(work["Navn"], sort=False)[0] + 1
    stacked = pd.DataFrame({
        "post_id": np.repeat(np.arange(1, n + 1, dtype=np.int32), k),
        "topic_id": np.tile(np.arange(k, dtype=np.int8), n),
        "politician_id": np.repeat(politician_codes.astype(np.int32), k),
        "year_month": np.repeat(work["year_month"].to_numpy(dtype=np.int32), k),
        "election_period": np.repeat(election, k),
        # Metadata only: needed for day-relative election plots, with no
        # effect on sample selection or historical covariates.
        "post_date": np.repeat(t.dt.strftime("%Y-%m-%d").to_numpy(), k),
        **{key: arr.reshape(n * k) for key, arr in arrays.items()},
    })
    stacked["y"] = stacked["y"].astype(np.int8)
    stacked["engaging_issue"] = stacked["engaging_issue"].astype(np.int8)
    for kind in ("likes", "comments", "shares"):
        stacked[f"engaging_issue_{kind}"] = stacked[f"engaging_issue_{kind}"].astype(np.int8)
    desc = {
        "posts": n, "politicians": len(np.unique(politician_codes)),
        "topic_rows": n * k,
        "topic_presence_rate": float(arrays["y"].mean()),
        "engaging_issue_rate": float(arrays["engaging_issue"].mean()),
        "feedback_col": feedback,
        "feedback_types": "likes, comments, shares",
        "election_posts": int(election.sum()),
        "outcome_sample": "substantive_only",
        "period": period,
    }
    return stacked, desc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--posts", type=Path, default=ROOT / "data" / "posts.parquet")
    parser.add_argument("--topics", type=Path, default=ROOT / "data" / "topic_prediction.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "stacked_models.csv")
    parser.add_argument("--feedback", choices=list(FEEDBACKS), default="likes_log",
                        help="Engagement measure for the unsuffixed feedback_advantage alias; all three measures are exported")
    parser.add_argument("--engagement", default="likes",
                        help="Engagement measure for the unsuffixed engaging_issue alias; all three measures are exported")
    parser.add_argument("--period", choices=["all", "campaign2015", "campaigns"], default="all")
    parser.add_argument("--max-posts", type=int, default=None,
                        help="Random diagnostic subset of focal posts; compute histories on the full sample first")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    for path in (args.posts, args.topics):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    # Apply the analysis-sample selection and chronological ordering.
    # Non-substantive posts are excluded here, before all historical measures.
    complete_posts = load_posts(args.posts, args.topics)
    print(f"Eligible substantive posts BEFORE rolling-window exclusions: {len(complete_posts):,}")

    # Compute the top-half engagement indicators on all eligible substantive
    # posts before excluding observations with incomplete lagged measures.
    flags = recent_top_half_indicator(complete_posts, engagement_col=args.engagement)
    flags_df = pd.DataFrame(flags, columns=[f"engaging_{t}" for t in TOP_COLS])
    flags_df.insert(0, "id", complete_posts["id"].to_numpy())
    # Calculate the indicator separately for each engagement measure.
    # Compute before removing incomplete 10-post histories.
    for kind in ("likes", "comments", "shares"):
        ranking = recent_top_half_indicator(complete_posts, engagement_col=kind)
        for j, topic in enumerate(TOP_COLS):
            flags_df[f"engaging_{topic}_{kind}"] = ranking[:, j]

    # Calculate rolling attention and feedback measures; apply missingness rules.
    analysis = build_measures(complete_posts)

    # Stack each retained post into 15 post–topic observations. Optional sample
    # restrictions are applied after the lagged measures are constructed.
    stacked, meta = make_stacked(
        analysis, flags_df, feedback=args.feedback,
        period=args.period, max_posts=args.max_posts, seed=args.seed,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    stacked.to_csv(args.out, index=False, float_format="%.12g")
    print(f"Saved: {args.out}")
    for key, value in meta.items():
        print(f"{key}: {value}")
    print("All Script 02 models use the same substantive-only stacked input rows.")


if __name__ == "__main__":
    main()
