"""Printed coefficients and standard errors from published economics papers.

Two hand-collected sets, both from the replication files of a published comment (MIT licence):
    2015 and 2018   21,740 tests by method (Brodeur, Cook and Heyes 2020)
    2005 to 2011    50,078 tests in three journals (Brodeur, Le, Sangnier and Zylberberg 2016)

The numbers were typed as text, so their last digit is known. Only 4 to 6% of them end in 0, where about 10%
should: final zeros were often dropped (0.10 became 0.1). Papers print a coefficient and its error with the same
decimals, so the shorter of the two is filled up with zeros. `padded=False` keeps the text as it was typed.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
PLAIN = r"[-+]?\d*\.?\d+"


def _whole(text, other):
    """Decimals of both strings, or None where one is not a plain number."""
    text = text.astype(str).str.strip().str.replace(",", "", regex=False)
    ok = text.str.fullmatch(PLAIN)
    places = text.where(ok).str.extract(r"\.(\d+)$")[0].str.len().fillna(0).astype(int)
    return text, ok, places


def digits(coefficient, error, padded=True, coefficient_too=True):
    """c, s and r (unit of the coefficient over unit of the error) from the two strings."""
    a, ok_a, da = _whole(coefficient, None)
    b, ok_b, db = _whole(error, None)
    ok = ok_a & ok_b
    if padded:
        da = db = np.maximum(da, db)
    s = (b.where(ok).astype(float).abs() * 10.0**db).round()
    out = pd.DataFrame(dict(s=s, r=10.0 ** (db - da)))
    if coefficient_too:
        out["c"] = (a.where(ok).astype(float).abs() * 10.0**da).round()
    out["fine"] = ok & (s > 0)
    return out


def recent(folder, padded=True, coefficient_too=True):
    d = pd.read_stata(
        Path(folder) / "MM_new.dta",
        convert_categoricals=False,
        columns=["mu_str", "sigma_str", "report", "method", "article", "journal", "year", "FINANCE"],
    )
    d = d[d.report == "s"].reset_index(drop=True)
    x = digits(d.mu_str, d.sigma_str, padded, coefficient_too)
    x["article"] = d[["journal", "year", "article"]].astype(str).agg("|".join, axis=1)  # numbers start again in every journal
    out = pd.concat([x, d[["method", "journal", "year", "FINANCE"]]], axis=1)
    return out[out.fine].drop(columns="fine").reset_index(drop=True)


def earlier(folder, padded=True, coefficient_too=True):
    d = pd.read_stata(
        Path(folder) / "final_stars_supp.dta",
        convert_categoricals=False,
        columns=[
            "coefficient",
            "standard_deviation",
            "journal_id",
            "year",
            "issue",
            "article_page",
            "main",
            "eye_catcher",
            "weight_article",
        ],
    )
    x = digits(d.coefficient, d.standard_deviation, padded, coefficient_too)
    x["article"] = d[["journal_id", "year", "issue", "article_page"]].astype(str).agg("|".join, axis=1)
    out = pd.concat([x, d[["year", "main", "eye_catcher", "weight_article"]]], axis=1)
    return out[out.fine].drop(columns="fine").reset_index(drop=True)
