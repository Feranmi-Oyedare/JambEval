"""Load JambEval question files into one consistent shape.

The original CSVs use slightly different column names (``Question`` vs
``question``, ``Correct Answer`` vs ``correct_answer`` ...). Everything is
normalised to: question, options, answer, year, subject, and, for image
questions, image_base64 / image_text.
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

SUBJECTS = ("english", "accounting", "physics", "geography")

TEXT_FILES = {
    "english": "text/english.csv",
    "accounting": "text/accounting.csv",
    "physics": "text/physics.csv",
    "geography": "text/geography.csv",
}
IMAGE_FILES = {
    "accounting": "image/accounting.csv",
    "physics": "image/physics.csv",
    "geography": "image/geography.csv",
}

_RENAME = {
    "question": "question",
    "options": "options",
    "correct answer": "answer",
    "correct_answer": "answer",
    "correct answers": "answer",
    "year": "year",
    "subject": "subject",
    "image_base64": "image_base64",
    "image_text": "image_text",
}


def normalise(df: pd.DataFrame, subject: str | None = None) -> pd.DataFrame:
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df.rename(columns={c: _RENAME[c.lower()] for c in df.columns if c.lower() in _RENAME})
    if subject and "subject" not in df:
        df["subject"] = subject.capitalize()
    df["answer"] = df["answer"].astype(str).str.strip().str.upper()
    if "year" in df:
        df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    return df.reset_index(drop=True)


def load(subject: str, image: bool = False, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    files = IMAGE_FILES if image else TEXT_FILES
    if subject not in files:
        raise ValueError(f"No {'image' if image else 'text'} set for {subject!r}")
    path = Path(data_dir) / files[subject]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. The question files are not in the repository; "
            "see data/README.md for how to request them and where to put them."
        )
    return normalise(pd.read_csv(path), subject)
