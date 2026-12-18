"""Command line entry point: `jambeval ocr | run | score | compare`."""
import argparse
import json
from pathlib import Path

import pandas as pd

from . import data, metrics

OUT = Path("outputs")


def _run(a):
    image = a.set == "image"
    if image:
        ocr_file = OUT / "ocr" / f"{a.subject}.csv"
        if not ocr_file.exists():
            raise SystemExit(f"{ocr_file} not found; run `jambeval ocr --subject {a.subject}` first.")
        df = pd.read_csv(ocr_file)
    else:
        df = data.load(a.subject)
    from .run import answer_questions
    llm_extraction = a.llm_extraction or a.model.startswith("deepseek-r1")
    res = answer_questions(df, a.model, a.prompting, a.subject, image=image,
                           temperature=a.temperature, llm_extraction=llm_extraction)
    path = OUT / "predictions" / f"{a.set}_{a.subject}_{a.model.replace(':', '-')}_{a.prompting}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(path, index=False)
    print(json.dumps(metrics.score(res), indent=2))
    print(metrics.by_year(res).to_string(index=False))
    print(f"saved {path}")


def _ocr(a):
    from .run import ocr_images
    res = ocr_images(data.load(a.subject, image=True), a.model)
    path = OUT / "ocr" / f"{a.subject}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(path, index=False)
    print(f"saved {path}")


def _score(a):
    df = pd.read_csv(a.predictions)
    print(json.dumps(metrics.score(df), indent=2))
    print(metrics.by_year(df).to_string(index=False))


def _compare(a):
    x, y = pd.read_csv(a.a), pd.read_csv(a.b)
    if len(x) != len(y) or not (x["question"] == y["question"]).all():
        raise SystemExit("The two files must cover the same questions in the same order.")
    print(json.dumps(metrics.mcnemar_test(x["answer"] == x["prediction"],
                                          y["answer"] == y["prediction"]), indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="jambeval")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="ask a model every question in a subject")
    r.add_argument("--subject", required=True, choices=data.SUBJECTS)
    r.add_argument("--model", required=True, help="Ollama model tag, e.g. gemma2:9b")
    r.add_argument("--prompting", default="zero-shot", choices=["zero-shot", "few-shot"])
    r.add_argument("--set", default="text", choices=["text", "image"])
    r.add_argument("--temperature", type=float, default=None,
                   help="leave unset to use Ollama's default, as in the paper")
    r.add_argument("--llm-extraction", action="store_true",
                   help="second-pass answer extraction with llama3.2 (always on for deepseek-r1)")
    r.set_defaults(func=_run)

    o = sub.add_parser("ocr", help="describe image questions with a vision model")
    o.add_argument("--subject", required=True, choices=list(data.IMAGE_FILES))
    o.add_argument("--model", default="llama3.2-vision")
    o.set_defaults(func=_ocr)

    s = sub.add_parser("score", help="re-score a saved predictions file")
    s.add_argument("predictions")
    s.set_defaults(func=_score)

    c = sub.add_parser("compare", help="McNemar's test between two predictions files")
    c.add_argument("a")
    c.add_argument("b")
    c.set_defaults(func=_compare)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
