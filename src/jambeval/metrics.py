"""Scoring: accuracy, per-year accuracy, macro-F1 and McNemar's test."""
import pandas as pd
from sklearn.metrics import f1_score


def score(df: pd.DataFrame, pred_col: str = "prediction") -> dict:
    correct = df["answer"] == df[pred_col]
    return {
        "n": int(len(df)),
        "correct": int(correct.sum()),
        "accuracy_pct": round(100 * correct.mean(), 2),
        "macro_f1": round(f1_score(df["answer"], df[pred_col], average="macro"), 4),
    }


def by_year(df: pd.DataFrame, pred_col: str = "prediction") -> pd.DataFrame:
    d = df.assign(correct=df["answer"] == df[pred_col])
    out = d.groupby("year")["correct"].agg(n="size", correct="sum").reset_index()
    out["accuracy_pct"] = (100 * out["correct"] / out["n"]).round(2)
    return out


def mcnemar_test(correct_a, correct_b, exact: bool = True) -> dict:
    """McNemar's test on paired per-question correctness of two models.

    ``correct_a`` and ``correct_b`` are boolean sequences over the same
    questions, in the same order.
    """
    from statsmodels.stats.contingency_tables import mcnemar

    a = pd.Series(correct_a, dtype=bool).to_numpy()
    b = pd.Series(correct_b, dtype=bool).to_numpy()
    table = [[int((a & b).sum()), int((a & ~b).sum())],
             [int((~a & b).sum()), int((~a & ~b).sum())]]
    res = mcnemar(table, exact=exact)
    return {"table": table, "statistic": float(res.statistic), "pvalue": float(res.pvalue)}
