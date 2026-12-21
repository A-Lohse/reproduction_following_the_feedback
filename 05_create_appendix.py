#!/usr/bin/env python3
"""Generate the descriptive and regression outputs for the manuscript appendix.

Outputs comprise three descriptive tables, six model tables, and the monthly
topic distribution figure. Regression tables use numbered model columns,
and AME tables report inference from 1,000 shared politician-cluster bootstrap
replications. Taxonomy and classifier-evaluation tables are included directly
in the appendix LaTeX source.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Works on headless cluster nodes.
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TOPICS = (
    "Agriculture, Environment & Food",
    "Crime & Justice",
    "Culture",
    "Defence",
    "Economy & Business",
    "Education",
    "Climate & Energy",
    "EU",
    "Foreign Policy",
    "Health Care",
    "Immigration & Religion",
    "Infrastructure",
    "Labour",
    "Social Policy & Welfare",
    "Science & Technology",
)
N_TOPICS = len(TOPICS)

# Topic colors are ordered from the bottom to the top of the stack.
TOPIC_COLORS = (
    "#4B91C3",  # Agriculture
    "#A6C8E6",  # Crime
    "#FF993E",  # Culture
    "#FFC69D",  # Defence
    "#55B050",  # Economy
    "#A4DD9C",  # Education
    "#E54C59",  # Climate
    "#F8959C",  # EU
    "#9875C2",  # Foreign
    "#D0B7DD",  # Health
    "#AC7C70",  # Immigration
    "#C9A49D",  # Infrastructure
    "#E18CCB",  # Labour
    "#F2B5CF",  # Social welfare
    "#969696",  # Science
)


def load_stacked(data_path: Path) -> pd.DataFrame:
    """Validate the 15-row-per-post multilabel structure and dates."""
    required = ["post_id", "topic_id", "y", "post_date", "politician_id",
                "feedback_advantage_likes", "feedback_advantage_comments",
                "feedback_advantage_shares", "own_topic_share", "other_topic_share"]
    df = pd.read_csv(data_path, usecols=required)
    if df.empty or df[required].isna().any().any():
        raise ValueError("Stacked data are empty or contain missing post/topic/outcome/date values.")
    for col in ("topic_id", "y"):
        values = pd.to_numeric(df[col], errors="raise")
        if not (values == values.astype("int64")).all():
            raise ValueError(f"{col} must have integer values")
        df[col] = values.astype("int64")
    if not df["topic_id"].between(0, N_TOPICS - 1).all():
        raise ValueError("Expected exactly the substantive topic IDs 0 through 14.")
    if not df["y"].isin((0, 1)).all():
        raise ValueError("Expected binary topic indicators in y (0 or 1).")
    df["post_date"] = pd.to_datetime(df["post_date"], errors="raise")
    if df["post_date"].isna().any():
        raise ValueError("Found unparseable post dates.")

    n_posts = int(df["post_id"].nunique())
    if len(df) != n_posts * N_TOPICS:
        raise ValueError("Each post must have exactly 15 stacked post-topic rows.")
    if df.duplicated(subset=["post_id", "topic_id"]).any():
        raise ValueError("Duplicate post-topic rows detected.")
    by_post = df.groupby("post_id", sort=False).agg(
        n_topics=("topic_id", "size"),
        n_labels=("y", "sum"),
        n_dates=("post_date", "nunique"),
    )
    if (by_post["n_topics"] != N_TOPICS).any():
        raise ValueError("At least one post does not have 15 topics.")
    if (by_post["n_labels"] < 1).any():
        raise ValueError("At least one post has no substantive topic; unexpected in the analytical sample.")
    if (by_post["n_dates"] != 1).any():
        raise ValueError("Some post-topic rows for the same post disagree on their dates.")
    return df


def topic_prevalence(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Count posts mentioning a topic and all positive topic labels."""
    n_posts = int(df["post_id"].nunique())
    topic_counts = df.groupby("topic_id", sort=False)["y"].sum().reindex(
        range(N_TOPICS), fill_value=0
    ).astype("int64")
    n_labels = int(topic_counts.sum())
    result = pd.DataFrame({
        "topic_id": range(N_TOPICS),
        "topic": TOPICS,
        "n_posts_with_topic": topic_counts.to_numpy(),
        "share_of_posts_pct": 100 * topic_counts.to_numpy() / n_posts,
        "share_of_labels_pct": 100 * topic_counts.to_numpy() / n_labels,
    })
    return result, n_posts, n_labels


def topic_timeline(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly shares of substantive topic assignments (sum=1 per month)."""
    labeled = df.loc[df["y"].eq(1), ["post_date", "topic_id"]].copy()
    labeled["month"] = labeled["post_date"].dt.to_period("M")
    counts = (
        labeled.groupby(["month", "topic_id"], observed=True)
        .size().unstack("topic_id", fill_value=0)
        .reindex(columns=range(N_TOPICS), fill_value=0)
        .sort_index()
    )
    if counts.empty:
        raise ValueError("No months with substantive topic assignments.")
    totals = counts.sum(axis=1)
    if (totals <= 0).any():
        raise ValueError("An observed month has zero substantive labels.")
    shares = counts.div(totals, axis=0)
    if not np.allclose(shares.sum(axis=1).to_numpy(), 1.0, rtol=0, atol=1e-10):
        raise AssertionError("Monthly topic shares fail to sum to 100%.")
    observed_months = counts.index
    expected_months = pd.period_range(observed_months.min(), observed_months.max(), freq="M")
    if len(observed_months) != len(expected_months):
        missing = expected_months.difference(observed_months)
        raise ValueError(f"No posts in month(s) {list(map(str, missing))}; "
                         "cannot draw an uninterrupted stacked timeline without imputing data.")

    out = shares.copy()
    out.columns = [f"topic_{i}_share" for i in range(N_TOPICS)]
    out.insert(0, "total_topic_labels", totals.to_numpy())
    out.insert(0, "month", observed_months.astype(str))
    return out.reset_index(drop=True)


def plot_timeline(timeline: pd.DataFrame, output_dir: Path) -> None:
    months = pd.to_datetime(timeline["month"] + "-01")
    values = [timeline[f"topic_{i}_share"].to_numpy(dtype=float) for i in range(N_TOPICS)]
    fig, ax = plt.subplots(figsize=(11.6, 5.3))
    fig.subplots_adjust(left=.085, right=.715, bottom=.14, top=.90)
    layers = ax.stackplot(months, *values, colors=TOPIC_COLORS, linewidth=0)
    ax.set_ylim(0, 1)
    ax.set_xlim(months.iloc[0], months.iloc[-1] + pd.offsets.MonthEnd(1))
    ax.set_title("Topics over time", fontsize=13, pad=12)
    ax.set_xlabel("Year", fontsize=10)
    ax.set_ylabel("Share of topic labels", fontsize=10)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(axis="both", labelsize=9)
    # Display the legend in reverse stacking order (top layer first).
    ax.legend(
        layers[::-1], TOPICS[::-1], title="Topic", fontsize=8.3,
        title_fontsize=9, loc="upper left", bbox_to_anchor=(1.012, 1.0),
        borderaxespad=0, frameon=False, labelspacing=.42, handlelength=1.6,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / "topic_timeline_stacked.png"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {png}")


def tex_escape(text: str) -> str:
    return text.replace("&", r"\&").replace("%", r"\%")


def latex_table(result: pd.DataFrame, n_posts: int, n_labels: int) -> str:
    lines = [
        r"% Generated by 05_create_appendix.py -- do not edit by hand.",
        r"% Requires booktabs and the manuscript's existing \floatnote command.",
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \begin{tabular}{r l r r}",
        r"        \toprule",
        r"        Topic label & Topic name & Share of posts & Share of labels \\",
        r"        \midrule",
    ]
    for row in result.itertuples(index=False):
        lines.append(
            f"        {row.topic_id} & {tex_escape(row.topic)} & "
            f"{row.share_of_posts_pct:.2f}\\% & {row.share_of_labels_pct:.2f}\\% \\\\"
        )
    lines += [
        r"        \bottomrule",
        r"    \end{tabular}",
        r"    \caption{Topics in the analytical sample}",
        r"    \label{tab:topic_share}",
        "    \\floatnote{The table shows topic prevalence among the "
        f"{n_posts:,} posts in the analytical sample, comprising {n_labels:,} substantive "
        "topic labels. Posts without a substantive political topic are excluded. "
        "Because posts may address more than one topic, the shares of posts do not "
        "necessarily sum to 100\\%; the shares of labels sum to 100\\%, apart "
        "from rounding.}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)



SD_TERMS = (
    ("feedback_advantage_likes", "Feedback advantage (likes)"),
    ("feedback_advantage_comments", "Feedback advantage (comments)"),
    ("feedback_advantage_shares", "Feedback advantage (shares)"),
    ("own_topic_share", "Own recent topic attention"),
    ("other_topic_share", "Wider issue salience"),
)


def standard_deviations(stacked: pd.DataFrame, models_dir: Path) -> pd.DataFrame:
    """Use the exact stacked observation weights and R's sample-SD convention."""
    rows = []
    for key, label in SD_TERMS:
        value = float(stacked[key].std(ddof=1))
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid standard deviation for {key}")
        rows.append({"term": key, "predictor": label, "sd": value,
                     "post_topic_observations": len(stacked)})
    result = pd.DataFrame(rows)

    model_sd_path = models_dir / "stacked_standard_deviations.csv"
    if model_sd_path.is_file():
        model_sds = pd.read_csv(model_sd_path)
        expected = {str(r.term): float(r.sd) for r in model_sds.itertuples()}
        for r in result.itertuples():
            if r.term not in expected:
                raise ValueError(f"Script 02 output missing {r.term}: {model_sd_path}")
            if not np.isclose(r.sd, expected[r.term], rtol=1e-5, atol=1e-8):
                raise ValueError(
                    f"Stacked data vs Script 02 SD mismatch for {r.term}: "
                    f"{r.sd:.8f} vs {expected[r.term]:.8f}. "
                    "Rerun Script 02 against the same stacked dataset."
                )
        if "n" in model_sds.columns and not (model_sds["n"] == len(stacked)).all():
            raise ValueError("Script 02 sample size differs from the stacked dataset")
    else:
        print(f"No {model_sd_path}; computing SDs directly from full stacked data.")
    return result


def latex_sd_table(result: pd.DataFrame) -> str:
    lines = [
        "% Generated by 05_create_appendix.py -- do not edit by hand.",
        r"\begin{table}[htbp]", r"    \centering",
        r"    \begin{tabular}{lr}", r"        \toprule",
        r"        Predictor & Standard deviation \\", r"        \midrule",
    ]
    for row in result.itertuples(index=False):
        lines.append(f"        {tex_escape(row.predictor)} & {row.sd:.3f} \\\\")
    lines.extend([
        r"        \bottomrule", r"    \end{tabular}",
        r"    \caption{Standard deviations of explanatory variables}",
        r"    \label{tab:std_deltaF}",
        r"    \floatnote{Standard deviations are calculated over all stacked post--topic "
        r"observations in the analytical sample (using the sample standard deviation). "
        r"The same one-standard-deviation increment is used for a given measure "
        r"across the main, topic-specific, and election comparisons.}",
        r"\end{table}", "",
    ])
    return "\n".join(lines)


def topic_prediction_file(proposed: Path) -> Path:
    """Accept either supported spelling of the topic-prediction filename."""
    if proposed.is_file():
        return proposed
    if proposed.name == "topic_prediction.csv":
        legacy = proposed.with_name("topic_prediciton.csv")
        if legacy.is_file():
            return legacy
    raise FileNotFoundError(f"Topic predictions not found: {proposed}")


def sample_flow(posts_path: Path, topics_path: Path,
                final_stacked: pd.DataFrame) -> pd.DataFrame:
    """Mirror Script 01's filtering from the classified, non-topical-inclusive pool.

    The first counted row is AFTER post ID deduplication, date/parliament
    restrictions and an inner join to the predicted topic labels. This does
    not claim to document earlier data collection or cleaning.
    """
    post_cols = ["id", "date", "created_time", "in_parliament", "Navn"]
    if posts_path.suffix.lower() == ".csv":
        posts = pd.read_csv(posts_path, usecols=post_cols,
                            parse_dates=["date", "created_time"])
    else:
        posts = pd.read_parquet(posts_path, columns=post_cols)
    if posts[post_cols].isna().all().any():
        raise ValueError("An essential posts column is entirely missing")
    posts = posts.drop_duplicates(subset=["id"], keep="first")
    posts = posts.loc[posts["date"] >= pd.Timestamp("2011-01-01")]
    posts = posts.loc[posts["in_parliament"].astype(bool)].copy()

    labels = pd.read_csv(topics_path, index_col=0)
    if labels.shape[1] != 17:
        raise ValueError("Topic CSV should contain 16 labels and one post ID "
                         "after dropping the first index column")
    labels.columns = [str(i) for i in range(16)] + ["id"]
    merged = posts.merge(labels, on="id", how="inner")
    if merged["id"].duplicated().any():
        raise ValueError("Nonunique joined post IDs; check duplicate rows in topic predictions")

    def stage(label: str, frame: pd.DataFrame) -> dict:
        return {"stage": label, "unique_posts": int(frame["id"].nunique()),
                "politicians": int(frame["Navn"].nunique())}

    counts = [stage("Classified parliamentary posts (including non-topical)", merged)]
    active_labels = merged[[str(i) for i in range(15)]].fillna(0).gt(0).any(axis=1)
    substantive = merged.loc[active_labels].copy()
    counts.append(stage("Posts with at least one substantive topic", substantive))
    substantive["year"] = substantive["created_time"].dt.year
    # Count substantive posts per politician and calendar year.
    counts_by_year = substantive.groupby(["Navn", "year"]).size().ge(10)
    eligible = counts_by_year.groupby(level="Navn").sum().ge(4)
    qualified = substantive.loc[substantive["Navn"].isin(eligible[eligible].index)]
    counts.append(stage("Posts from MPs meeting the activity threshold", qualified))

    n_post = int(final_stacked["post_id"].nunique())
    n_mp = int(final_stacked["politician_id"].nunique())
    counts.append({"stage": "Posts retained with complete historical measures",
                   "unique_posts": n_post, "politicians": n_mp})
    result = pd.DataFrame(counts)
    if not (result["unique_posts"].diff().dropna() <= 0).all():
        raise ValueError("Sample count rises after filtering; check input dataset versions")
    if n_mp != result.iloc[-2]["politicians"]:
        raise ValueError("MP count mismatch with Script 01; are the source files identical?")
    return result


def latex_sample_table(result: pd.DataFrame) -> str:
    lines = [
        "% Generated by 05_create_appendix.py -- do not edit by hand.",
        r"\begin{table}[htbp]", r"    \centering",
        r"    \begin{tabular}{lrr}", r"        \toprule",
        r"        Sample restriction & Posts & MPs \\", r"        \midrule",
    ]
    for r in result.itertuples(index=False):
        lines.append(f"        {tex_escape(r.stage)} & {r.unique_posts:,} & {r.politicians:,} \\\\")
    lines.extend([
        r"        \bottomrule", r"    \end{tabular}",
        r"    \caption{Construction of the analytical sample}",
        r"    \label{tab:sample_construction}",
        r"    \floatnote{The starting count is the classified dataset after retaining "
        r"parliamentary posts from 2011 onward and merging the post-level topic "
        r"predictions; it includes non-topical posts. The activity threshold is "
        r"at least ten substantive posts in "
        r"each of at least four calendar years. The final restriction removes "
        r"posts without the historical measures required for estimation.}",
        r"\end{table}", "",
    ])
    return "\n".join(lines)


# Import the shared result readers, validation, and formatting helpers from Script 04.
# Model tables use grouped, numbered columns with estimate and standard error
# rows; AME tables additionally report percentile confidence intervals.
from importlib import util as import_util


def _load_publication_helpers():
    spec = import_util.spec_from_file_location("stacked_main_tables", ROOT / "04_make_stacked_tables.py")
    if spec is None or spec.loader is None:
        raise ImportError("Place Script 04 alongside Script 05")
    module = import_util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_appendix_model_tables(frames, out: Path, h) -> None:
    """Render the six supplementary regression and AME tables (A8–A13)."""
    h.validate_inference(frames)
    out.mkdir(parents=True, exist_ok=True)
    coefs, ames = frames["coefs"], frames["ames"]
    diags = frames["diagnostics"]
    topic_coefs, topic_ames = frames["topic_coefs"], frames["topic_ames"]
    diffs = frames["ame_diffs"]
    labels = [("Own recent topic attention", "own_topic_share"),
              ("Wider issue salience", "other_topic_share")]
    esc = h.tex_escape
    fmt = h.fmt
    row_end = r" \\"
    base_note = ("Logistic regression coefficients on the original scale; politician-clustered standard errors in parentheses. "
                 "* p<0.05, ** p<0.01, *** p<0.001. ")
    ame_note = ("Average marginal effects (percentage points); bootstrap standard errors in parentheses and 95% percentile "
                "bootstrap confidence intervals in brackets. All AMEs use 1,000 shared politician-cluster resamples, "
                "refitting the models and fixed effects. Continuous predictors increase by one full-sample SD. ")

    def cols(*models):
        return [(m, f) for m in models for f in h.FEEDBACKS]

    def line(values):
        return " & ".join(esc(v) for v in values) + row_end

    def header(models, first=1):
        groups = [rf"\multicolumn{{3}}{{c}}{{{esc(m)}}}" for m in models]
        return [" & " + " & ".join(groups) + row_end,
                "".join(rf"\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(len(models))),
                line(["", *[f"({i})" for i in range(first, first+3*len(models))]]),
                line(["", *[f.title() for _, f in cols(*models)]]), r"\midrule"]

    def coef(m, f, term):
        if term is None:
            return None
        r = h.one(coefs, model=m, feedback=f, term=term)
        return r

    def interaction(m, f):
        if m not in ("E1", "E2"):
            return None
        x = f"feedback_advantage_{f}"
        rows = coefs.loc[(coefs.model==m)&(coefs.feedback==f)&coefs.term.isin([f"{x}:election_period", f"election_period:{x}"])]
        if len(rows) != 1:
            raise ValueError(f"Expected a single interaction for {m}/{f}")
        return rows.iloc[0]

    def ame(m, f, term, period=None):
        if term is None:
            return None
        subset = ames.loc[ames.election_period.isna()] if period is None else ames.loc[ames.election_period.eq(period)]
        return h.one(subset, model=m, feedback=f, term=term)

    def coef_rows(label, values):
        estimates, ses = [], []
        for r in values:
            if r is None:
                estimates.append(""); ses.append(""); continue
            if not np.isfinite([r.estimate, r.se_cluster, r.p_cluster]).all() or r.se_cluster < 0 or not 0 <= r.p_cluster <= 1:
                raise ValueError(f"Invalid coefficient record: {r.to_dict()}")
            estimates.append(fmt(r.estimate)+h.stars(r.p_cluster))
            ses.append(f"({fmt(r.se_cluster)})")
        return [line([label, *estimates]), line(["", *ses])]

    def ame_rows(label, values, *, difference=False):
        estimates, ses, intervals = [], [], []
        for r in values:
            if r is None:
                estimates.append(""); ses.append(""); intervals.append(""); continue
            val = r.AME_difference_pp if difference else r.AME_pp
            se = r.AME_se_pp if "AME_se_pp" in r.index else 100*r["std.error"]
            estimates.append(fmt(val))
            ses.append(f"({fmt(se)})")
            intervals.append(f"[{fmt(r.AME_low_pp)}, {fmt(r.AME_high_pp)}]")
        return [line([label,*estimates]), line(["",*ses]), line(["",*intervals])]

    def diagnostics(columns, *, is_ame=False):
        rows = [r"\midrule", line(["Politician fixed effects", *["Yes"]*len(columns)]),
                line(["Topic fixed effects", *["Yes"]*len(columns)]),
                line(["Politician-clustered " + ("bootstrap" if is_ame else "SE"), *["Yes"]*len(columns)])]
        if is_ame:
            rows.append(line(["Bootstrap replications", *["1,000"]*len(columns)]))
        for label, field in [("Unique posts", "n_posts"), ("Post-topic observations", "nobs"), ("Politicians", "n_politicians")]:
            rows.append(line([label,*[h.integer(h.one(diags, feedback=f, model=m)[field]) for m,f in columns]]))
        return rows

    def emit(slug, label, title, panels, note):
        # Each panel has its own model headings but one table label/number.
        # Single spacing is local to the float so dense AME tables fit more readily.
        # Cap the table width at the manuscript text width.
        source = [r"% Generated by 05_create_appendix.py -- do not edit by hand.",
                  r"\begin{table}[!htbp]", r"\centering", r"\singlespacing",
                  rf"\caption{{{esc(title)}}}", rf"\label{{tab:{label}}}"]
        for i,(models, content) in enumerate(panels):
            if i:
                source += [r"\par\medskip"]
            n = len(cols(*models))
            source += [r"\setbox0=\hbox{%", r"\footnotesize" if n==3 else r"\small", rf"\begin{{tabular}}{{l{'r'*n}}}", r"\toprule", *header(models, first=1+sum(len(cols(*x[0])) for x in panels[:i])), *content,
                       r"\bottomrule", r"\end{tabular}%", "}", r"\ifdim\wd0>\linewidth\resizebox{\linewidth}{!}{\box0}\else\box0\fi"]
        source += [r"\par\smallskip", r"\begin{minipage}{\linewidth}", r"\footnotesize " + esc(note), r"\end{minipage}", r"\end{table}", ""]
        path = out / (slug + ".tex")
        path.write_text("\n".join(source), encoding="utf-8")
        print(f"Saved {path}")

    # A8: unstandardized coefficients for four specifications in two six-column panels.
    panels=[]
    for models in [("A1","A2"),("E1","E2")]:
        c=cols(*models)
        rows=coef_rows("Feedback advantage", [coef(m,f,f"feedback_advantage_{f}") for m,f in c])
        if models[0].startswith("E"):
            rows += coef_rows("Election period",[coef(m,f,"election_period") for m,f in c])
            rows += coef_rows("Feedback advantage × election",[interaction(m,f) for m,f in c])
        for label, term in labels:
            rows += coef_rows(label,[coef(m,f,term) if m.endswith("2") else None for m,f in c])
        rows += diagnostics(c)
        panels.append((models,rows))
    emit("appendix_logit_pooled", "appendix_logit_pooled", "Pooled and election logistic regression estimates", panels,
         base_note+"A1 and E1 omit the two attention controls; A2 and E2 include them. E1 and E2 interact feedback advantage with the election-period indicator.")

    # A9: 15 direct interaction slopes, plus common attention coefficients.
    c=cols("T1"); rows=[]
    for i, topic in enumerate(TOPICS):
        rows += coef_rows(topic, [h.one(topic_coefs,feedback=f,model=m,topic_id=i) for m,f in c])
    rows += [r"\midrule"]
    for label,term in labels:
        rows += coef_rows(label,[coef(m,f,term) for m,f in c])
    rows += diagnostics(c)
    emit("appendix_logit_topics", "appendix_logit_topics", "Topic-specific logistic regression estimates", [(('T1',),rows)],
         base_note+"Each column is one pooled model with fifteen topic-specific feedback slopes and common coefficients for the two attention controls. No reference topic is omitted.")

    # A10: probability contrasts for A1/A2 and E1/E2, including the paired E2 difference.
    panels=[]
    for models in [("A1","A2"),("E1","E2")]:
        c=cols(*models); rows=[]
        if models[0].startswith("E"):
            for period,label in [(0,"Feedback advantage: outside elections"),(1,"Feedback advantage: during elections")]:
                rows += ame_rows(label,[ame(m,f,f"feedback_advantage_{f}",period) for m,f in c])
            rows += ame_rows("During minus outside",[h.one(diffs,model=m,feedback=f) if m=="E2" else None for m,f in c],difference=True)
            rows += [line(["Centered-bootstrap p-value", *[("<0.001" if (r:=h.one(diffs, model=m,feedback=f)).p_boot<.001 else fmt(r.p_boot)) if m=="E2" else "" for m,f in c]])]
        else:
            rows += ame_rows("Feedback advantage",[ame(m,f,f"feedback_advantage_{f}") for m,f in c])
            for label,term in labels:
                rows += ame_rows(label,[ame(m,f,term) if m=="A2" else None for m,f in c])
        rows += diagnostics(c,is_ame=True)
        panels.append((models,rows))
    emit("appendix_ame_pooled_bootstrap","appendix_ame_pooled","Average marginal effects from pooled and election models",panels,
         ame_note+"Both election conditions use the same reference observations. E2 differences are during minus outside; p-values are two-sided centered-bootstrap tests.")

    # A11: topic-specific probability contrasts. Use compact two-line rows (SE
    # and interval on the same second line) to keep all 15 topics on one page.
    c=cols("T1"); rows=[]
    for i,topic in enumerate(TOPICS):
        vals=[h.one(topic_ames,model=m,feedback=f,topic_id=i) for m,f in c]
        rows += [line([topic,*[fmt(r.AME_pp) for r in vals]]),
                 line(["", *[f"({fmt(r.AME_se_pp if 'AME_se_pp' in r.index else 100*r['std.error'])}) [{fmt(r.AME_low_pp)}, {fmt(r.AME_high_pp)}]" for r in vals]])]
    rows+=diagnostics(c,is_ame=True)
    emit("appendix_ame_topics_bootstrap","appendix_ame_topics","Topic-specific average marginal effects",[(('T1',),rows)],
         ame_note+"AMEs average over observations of the relevant topic. The intervals quantify uncertainty in individual AMEs, not differences between topics.")

    # A12: logistic regression coefficients for B1 and B2.
    c=cols("B1","B2")
    rows=coef_rows("Engaging-topic indicator",[coef(m,f,f"engaging_issue_{f}") for m,f in c])
    for label,term in labels:
        rows+=coef_rows(label,[coef(m,f,term) if m=="B2" else None for m,f in c])
    rows+=diagnostics(c)
    emit("appendix_alternative_logit","appendix_alternative_logit","Logistic regression estimates using the alternative feedback measure",[(('B1','B2'),rows)],
         base_note+"B1 omits the attention controls; B2 includes them. The feedback indicator is binary.")
    # A13: B1/B2 AMEs; binary contrast is 0 to 1, not +1 SD.
    rows=ame_rows("Engaging-topic indicator (0 to 1)",[ame(m,f,f"engaging_issue_{f}") for m,f in c])
    for label,term in labels:
        rows+=ame_rows(label,[ame(m,f,term) if m=="B2" else None for m,f in c])
    rows+=diagnostics(c,is_ame=True)
    emit("appendix_alternative_ame_bootstrap","appendix_alternative_ame","Average marginal effects using the alternative feedback measure",[(('B1','B2'),rows)],
         ame_note+"The binary feedback indicator changes from zero to one; the attention controls increase by one full-sample SD.")


def create_appendix_model_outputs(models: Path, out: Path) -> None:
    h = _load_publication_helpers()
    frames = h.read_inputs(models)
    make_appendix_model_tables(frames, out, h)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "stacked_models.csv",
                        help="Script 01's stacked analytical sample")
    parser.add_argument("--posts", type=Path, default=ROOT / "data" / "posts.parquet",
                        help="Post dataset used in Script 01 (supports .parquet or .csv)")
    parser.add_argument("--topics", type=Path, default=ROOT / "data" / "topic_prediction.csv",
                        help="Topic predictions used in Script 01")
    parser.add_argument("--models", type=Path, default=ROOT / "models_jop",
                        help="Script 02 outputs for model tables and SD consistency checking")
    parser.add_argument("--out", type=Path, default=ROOT / "tables_jop",
                        help="Output folder for appendix tables")
    parser.add_argument("--figures-out", "--plots-out", dest="figures_out", type=Path, default=ROOT / "plots_jop",
                        help="Output folder for the topic timeline PNG")
    parser.add_argument("--skip-sample-flow", action="store_true",
                        help="Generate all other outputs without post/classifier source files")
    parser.add_argument("--skip-model-results", action="store_true",
                        help="Only generate appendix topic/sample outputs, without 02 regression CSVs")
    parser.add_argument("--model-tables-only", action="store_true",
                        help="Regenerate only A8–A13, without loading source data or generating figures")
    args = parser.parse_args()
    if args.model_tables_only:
        if args.skip_model_results:
            parser.error("--model-tables-only conflicts with --skip-model-results")
        create_appendix_model_outputs(args.models, args.out)
        return
    if not args.data.is_file():
        parser.error(f"Stacked dataset not found: {args.data}")
    if not args.skip_sample_flow:
        if not args.posts.is_file():
            parser.error(f"Cannot compute sample flow without posts dataset: {args.posts}. "
                         "Use --skip-sample-flow to generate only topic/SD outputs.")
        try:
            topics_path = topic_prediction_file(args.topics)
        except FileNotFoundError as exc:
            parser.error(str(exc))

    df = load_stacked(args.data)
    topic_result, n_posts, n_labels = topic_prevalence(df)
    timeline = topic_timeline(df)
    sds = standard_deviations(df, args.models)
    args.out.mkdir(parents=True, exist_ok=True)

    (args.out / "topic_share.tex").write_text(latex_table(topic_result, n_posts, n_labels), encoding="utf-8")
    plot_timeline(timeline, args.figures_out)
    (args.out / "variable_standard_deviations.tex").write_text(latex_sd_table(sds), encoding="utf-8")

    if not args.skip_sample_flow:
        flow = sample_flow(args.posts, topics_path, df)
        (args.out / "sample_construction.tex").write_text(latex_sample_table(flow), encoding="utf-8")
        print(flow.to_string(index=False))

    print(f"Analytical sample: {n_posts:,} unique posts, {n_labels:,} topic labels")
    print(f"Topic rows: {n_posts * N_TOPICS:,}; labels per post: {n_labels / n_posts:.3f}")
    print(f"Timeline: {len(timeline)} months, {timeline['month'].iloc[0]}–{timeline['month'].iloc[-1]}")
    if not args.skip_model_results:
        create_appendix_model_outputs(args.models, args.out)
    print(f"Appendix tables written to {args.out}, figures to {args.figures_out}")


if __name__ == "__main__":
    main()
