import pandas as pd
import pytest

from jambeval import metrics
from jambeval.data import normalise
from jambeval.extract import extract_option
from jambeval.prompts import FEW_SHOT_SYSTEM, ZERO_SHOT_SYSTEM, system_prompt


@pytest.mark.parametrize("raw,expected", [
    ("B", "B"),
    ("C \n", "C"),
    ("Answer: D", "D"),
    ("<think>maybe A, maybe B</think>\n\nC", "C"),
    ("Null", "Null"),
    ("I am not sure", "Null"),
    ("A. 12V", "A"),
])
def test_extract_option(raw, expected):
    assert extract_option(raw) == expected


def test_normalise_handles_both_column_styles():
    a = normalise(pd.DataFrame({"Unnamed: 0": [0], "Question": ["q"], "Options": ["o"],
                                "Year": [2001], "Correct Answer": [" c"]}), "accounting")
    b = normalise(pd.DataFrame({"question": ["q"], "options": ["o"], "Year": [2001.0],
                                "correct_answer": ["C"]}), "physics")
    for df in (a, b):
        assert {"question", "options", "answer", "year", "subject"} <= set(df.columns)
        assert df.loc[0, "answer"] == "C" and df.loc[0, "year"] == 2001


def test_score_and_by_year():
    df = pd.DataFrame({"answer": list("ABCD"), "prediction": ["A", "B", "Null", "A"],
                       "year": [2001, 2001, 2002, 2002]})
    s = metrics.score(df)
    assert s["correct"] == 2 and s["accuracy_pct"] == 50.0
    y = metrics.by_year(df)
    assert y["correct"].tolist() == [2, 0]


def test_mcnemar_table():
    r = metrics.mcnemar_test([1, 1, 0, 0, 1], [1, 0, 1, 0, 0])
    assert r["table"] == [[1, 2], [1, 1]]
    assert 0 <= r["pvalue"] <= 1


def test_prompt_selection():
    assert system_prompt("zero-shot", "physics") == ZERO_SHOT_SYSTEM
    assert system_prompt("few-shot", "accounting") == FEW_SHOT_SYSTEM["accounting"]
    assert system_prompt("few-shot", "english") == FEW_SHOT_SYSTEM["general"]
    with pytest.raises(ValueError):
        system_prompt("one-shot", "physics")
