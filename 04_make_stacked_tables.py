#!/usr/bin/env python3
"""Generate Table A7 and provide shared regression-table formatting and validation.

The table reports the estimated coefficients from the A2 and E2 logistic
regressions for likes, comments, and shares, with politician-clustered standard
errors and model diagnostics.
"""
from __future__ import annotations
import argparse
import math
from pathlib import Path
import pandas as pd
import numpy as np

FEEDBACKS = ("likes", "comments", "shares")
MODEL_ORDER = ("A1", "A2", "B1", "B2", "E1", "E2", "T1")
INPUT_FILES = {
    "coefs": "stacked_coefficients.csv",
    "ames": "stacked_average_comparisons.csv",
    "topic_coefs": "stacked_topic_effects.csv",
    "topic_ames": "stacked_topic_average_comparisons.csv",
    "diagnostics": "stacked_diagnostics.csv",
    "sds": "stacked_standard_deviations.csv",
    "ame_diffs": "stacked_election_ame_differences.csv",
}


def fmt(value, decimals=3, *, signed=False):
    if value is None or pd.isna(value):
        return "—"
    x = float(value)
    if not math.isfinite(x):
        return "—"
    return f"{x:+,.{decimals}f}" if signed else f"{x:,.{decimals}f}"

def integer(value):
    return f"{int(value):,}" if not pd.isna(value) else "—"

def stars(p):
    if pd.isna(p):
        return ""
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""

def one(df, **filters):
    matched = df
    for key, value in filters.items():
        matched = matched.loc[matched[key] == value]
    if len(matched) != 1:
        raise ValueError(f"Expected one result for {filters}; found {len(matched)}")
    return matched.iloc[0]

def tex_escape(s):
    s = str(s)
    # Escape LaTeX special characters in a single pass.
    mapping = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "_": r"\_",
               "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}",
               "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
               "—": "---", "–": "--", "−": r"$-$", "×": r"$\times$", "<": r"$<$", ">": r"$>$"}
    return "".join(mapping.get(c, c) for c in s)

def latex(title, label, headers, rows, note):
    colspec = "l" + "r" * (len(headers) - 1)
    lines = [r"\begin{table}[!htbp]", r"\centering",
             rf"\caption{{{tex_escape(title)}}}", rf"\label{{tab:{label}}}",
             r"\resizebox{\linewidth}{!}{%", rf"\begin{{tabular}}{{{colspec}}}",
             r"\toprule", " & ".join(map(tex_escape, headers)) + r" \\", r"\midrule"]
    lines += [" & ".join(map(tex_escape, row)) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}%", r"}",
              r"\par\smallskip", r"\begin{minipage}{\linewidth}",
              r"\footnotesize " + tex_escape(note), r"\end{minipage}", r"\end{table}"]
    return "\n".join(lines) + "\n"

def main_table_six_columns(report, frames, feedbacks):
    """Create Main_tabel: six pooled logistic models (A2 and E2).

    A2: likes/comments/shares (columns 1-3).
    E2: likes/comments/shares with election interaction (columns 4-6).
    Report unstandardized logistic regression coefficients and clustered standard errors.
    """
    if tuple(feedbacks) != FEEDBACKS:
        # A7 requires the three engagement models.
        print("Skipping six-column Main_tabel: all three feedback types are required.")
        return
    coefs, diags = frames["coefs"], frames["diagnostics"]
    cols = [("A2", f) for f in FEEDBACKS] + [("E2", f) for f in FEEDBACKS]
    headers = ["", *[f"({i}) {f.title()}" for i, (_, f) in enumerate(cols, 1)]]
    rows = []

    def coefficient_row(label, selector):
        estimates, ses = [], []
        for model, feedback in cols:
            term = selector(model, feedback)
            if term is None:
                estimates.append("")
                ses.append("")
                continue
            r = one(coefs, feedback=feedback, model=model, term=term)
            estimates.append(fmt(r.estimate) + stars(r.p_cluster))
            ses.append(f"({fmt(r.se_cluster)})")
        rows.append([label, *estimates])
        rows.append(["", *ses])

    coefficient_row("Feedback advantage",
                    lambda model, f: "feedback_advantage_" + f)
    coefficient_row("Election period",
                    lambda model, f: "election_period" if model == "E2" else None)

    def interaction(model, feedback):
        if model != "E2":
            return None
        focal = "feedback_advantage_" + feedback
        candidates = (focal + ":election_period", "election_period:" + focal)
        present = [v for v in candidates if len(coefs.loc[
            (coefs.feedback == feedback) & (coefs.model == model) & (coefs.term == v)])]
        if len(present) != 1:
            raise ValueError(f"Expected one election feedback interaction for {feedback}; found {present}")
        return present[0]

    coefficient_row("Feedback advantage × election", interaction)
    coefficient_row("Own recent topic attention",
                    lambda model, f: "own_topic_share")
    coefficient_row("Wider issue salience",
                    lambda model, f: "other_topic_share")
    rows.extend([
        ["Politician fixed effects", *(["Yes"] * 6)],
        ["Topic fixed effects", *(["Yes"] * 6)],
        ["Politician-clustered SE", *(["Yes"] * 6)],
        ["Unique posts", *[integer(one(diags, feedback=f, model=m).n_posts)
                             for m, f in cols]],
        ["Post-topic observations", *[integer(one(diags, feedback=f, model=m).nobs)
                                      for m, f in cols]],
        ["Politicians", *[integer(one(diags, feedback=f, model=m).n_politicians)
                          for m, f in cols]],
    ])
    note = ("Logistic regression coefficients; politician-clustered standard errors "
            "in parentheses. Columns (1)–(3): pooled controlled models (A2); "
            "columns (4)–(6): election-interaction models (E2). "
            "All models include politician and topic fixed effects. "
            "* p<0.05, ** p<0.01, *** p<0.001.")
    slug = "Main_tabel"
    report.add(slug, "Feedback advantage and subsequent issue attention", headers, rows, note)

    # Group the model columns by pooled and election-interaction specifications.
    path = report.out / (slug + ".tex")
    lines = path.read_text(encoding="utf-8").splitlines()
    top = lines.index(r"\toprule")
    mid = lines.index(r"\midrule", top + 1)
    linebreak = "\\" * 2
    lines[top:mid+1] = [
        r"\toprule",
        r" & \multicolumn{3}{c}{Main models} & \multicolumn{3}{c}{Election interactions} " + linebreak,
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        " & (1) & (2) & (3) & (4) & (5) & (6) " + linebreak,
        " & Likes & Comments & Shares & Likes & Comments & Shares " + linebreak,
        r"\midrule",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

class Report:
    def __init__(self, out):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)

    def add(self, slug, title, headers, rows, note):
        path = self.out / f"{slug}.tex"
        path.write_text(latex(title, slug, headers, rows, note), encoding="utf-8")
        print(f"Saved {path}")


def read_inputs(folder):
    return {key: pd.read_csv(Path(folder) / filename)
            for key, filename in INPUT_FILES.items()}


def validate_inference(frames):
    """Strict publication gate: all seven models, all three feedback types, 1000 draws."""
    expected = {(f, m) for f in FEEDBACKS for m in MODEL_ORDER}
    diag = frames["diagnostics"]
    if diag.duplicated(["feedback", "model"]).any() or set(zip(diag.feedback, diag.model)) != expected:
        raise ValueError("Expected exactly 21 unique model diagnostics.")
    for key, models in (("ames", set(MODEL_ORDER)-{"T1"}), ("topic_ames", {"T1"}), ("ame_diffs", {"E2"})):
        df = frames[key]
        if set(zip(df.feedback, df.model)) != {(f, m) for f in FEEDBACKS for m in models}:
            raise ValueError(f"Incomplete model families in {key}")
        if not df.ci_method.eq("politician_cluster_bootstrap_percentile").all() or not pd.to_numeric(df.bootstrap_reps, errors="raise").eq(1000).all():
            raise ValueError(f"{key}: publication requires exactly 1000 bootstrap replications for every AME.")
        estimate = "AME_difference_pp" if key == "ame_diffs" else "AME_pp"
        cols = [estimate, "AME_low_pp", "AME_high_pp"]
        se = (df["AME_se_pp"] if "AME_se_pp" in df else 100 * df["std.error"])
        if not np.isfinite(df[cols].to_numpy(dtype=float)).all() or not np.isfinite(se).all() or (se < 0).any() or (df.AME_low_pp > df.AME_high_pp).any():
            raise ValueError(f"Invalid estimate, SE or interval in {key}")
    d = frames["ame_diffs"]
    if len(d) != 3 or not d.p_boot.between(0, 1).all() or not d.test_method.eq("two_sided_centered_bootstrap").all():
        raise ValueError("Expected three valid centered-bootstrap E2 contrasts")
    a = frames["ames"]
    for f in FEEDBACKS:
        focal = f"feedback_advantage_{f}"
        e0 = one(a, feedback=f, model="E2", term=focal, election_period=0)
        e1 = one(a, feedback=f, model="E2", term=focal, election_period=1)
        diff = one(d, feedback=f, model="E2")
        if not np.isclose(e1.AME_pp-e0.AME_pp, diff.AME_difference_pp, atol=1e-8, rtol=1e-8):
            raise ValueError(f"Stale election contrast for {f}")
    return 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models_jop"))
    parser.add_argument("--out", type=Path, default=Path("tables_jop"))
    args = parser.parse_args()
    # A7 needs only the actual coefficients and model diagnostics, not the bootstrap.
    frames = {key: pd.read_csv(args.models / INPUT_FILES[key]) for key in ("coefs", "diagnostics")}
    main_table_six_columns(Report(args.out), frames, FEEDBACKS)


if __name__ == "__main__":
    main()
