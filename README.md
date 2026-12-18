# JambEval

**Benchmarking open-source LLMs on Nigerian university entrance exam questions**

JambEval tests how well small, locally run language models answer real past
questions from Nigeria's Unified Tertiary Matriculation Examination (UTME),
set by the Joint Admissions and Matriculation Board (JAMB). Most exam
benchmarks come from Western or East Asian school systems. JambEval looks at
an African curriculum instead.

- **Subjects:** English Language, Accounting, Physics, Geography
- **Years:** 1994–2013
- **Questions:** 1,639 text questions and 202 image questions (diagrams, maps, tables)
- **Models (via [Ollama](https://ollama.com)):** Llama 3.1 8B, Llama 3.2 3B, Gemma 2 9B, DeepSeek-R1 1.5B, DeepSeek-R1 8B
- **Image pipeline:** Llama 3.2-Vision 11B describes the image, then a text model answers
- **Prompting:** zero-shot, and few-shot with chain-of-thought (CoT)
- **Metrics:** accuracy (overall and by year), macro-F1, McNemar's test for paired model comparisons

This work was done at the [Hamoye Foundation](https://hamoye.org).

## How it works

```mermaid
flowchart LR
    D[UTME past questions<br/>.docx] --> X[Extract questions,<br/>options, answers]
    X --> T[Text questions]
    X --> I[Image questions<br/>base64]
    I --> O[Llama 3.2-Vision<br/>image → text]
    T --> M[Answer with LLM<br/>zero-shot / few-shot CoT]
    O --> M
    M --> E[Extract option letter<br/>A / B / C / D / Null]
    E --> S[Score<br/>accuracy · macro-F1 · McNemar]
```

DeepSeek-R1 models write out their reasoning before answering. For those, the
`<think>` block is removed and llama3.2 pulls the option letter out of what is
left. A regex then keeps the first `A`, `B`, `C`, `D` or `Null`.

## Results

Zero-shot accuracy on the text questions, averaged over the four subjects:

| Model | Accuracy |
|---|---|
| Gemma 2 9B | 58.53% |
| DeepSeek-R1 8B | 55.44% |
| Llama 3.1 8B | 45.60% |
| DeepSeek-R1 1.5B | 37.01% |
| Llama 3.2 3B | 33.55% |

- Gemma 2 9B did best on the language-heavy subjects. Its best score was about 73% on Geography.
- Few-shot CoT helped most on Physics and Accounting. For Gemma 2, Physics went from 49.5% to 55.2% and Accounting from 51.0% to 55.9%.
- Image questions were much harder for every model. The vision model's descriptions often missed what mattered in circuit diagrams, maps and tables.

Per-subject numbers are in [`results/subject_accuracy.csv`](results/subject_accuracy.csv), and overall text/image numbers for both prompting strategies are in [`results/model_summary.csv`](results/model_summary.csv).

## Repository layout

```
JambEval/
├── src/jambeval/          # reusable code
│   ├── data.py            # load and normalise question files
│   ├── prompts.py         # the exact prompts used in the experiments
│   ├── extract.py         # turn model output into an option letter
│   ├── run.py             # run a model over a question set; OCR for images
│   ├── metrics.py         # accuracy, per-year accuracy, macro-F1, McNemar
│   └── cli.py             # `jambeval` command
├── notebooks/             # the original research notebooks, cleaned
├── results/               # reported result tables
├── data/                  # question files go here (not committed, see data/README.md)
└── tests/
```

The notebooks are the original working notebooks, kept so the work can be
traced. Saved outputs were cleared and file paths made relative. The `src/`
package does the same experiments as a repeatable command.

## Getting started

1. Install [Ollama](https://ollama.com) and pull the models:

   ```bash
   ollama pull llama3.1:8b
   ollama pull llama3.2
   ollama pull gemma2:9b
   ollama pull deepseek-r1:1.5b
   ollama pull deepseek-r1:8b
   ollama pull llama3.2-vision   # image questions only; needs ~11 GB free RAM
   ```

2. Install JambEval:

   ```bash
   git clone https://github.com/Feranmi-Oyedare/JambEval.git
   cd JambEval
   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev]"          # add ,notebooks for the notebooks
   pytest                           # runs without Ollama or data
   ```

3. Put the question files in `data/` (see [`data/README.md`](data/README.md)).

4. Run:

   ```bash
   # one model, one subject, one prompting strategy
   jambeval run --subject geography --model gemma2:9b --prompting zero-shot
   jambeval run --subject physics --model deepseek-r1:8b --prompting few-shot

   # image questions: describe the images once, then answer
   jambeval ocr --subject physics
   jambeval run --subject physics --set image --model gemma2:9b

   # re-score a saved run, or compare two models on the same questions
   jambeval score outputs/predictions/text_physics_gemma2-9b_zero-shot.csv
   jambeval compare outputs/predictions/text_physics_gemma2-9b_zero-shot.csv \
                    outputs/predictions/text_physics_deepseek-r1-8b_zero-shot.csv
   ```

   Each run saves the model's raw output for every question in
   `outputs/predictions/`, so you can re-score or compare later without
   re-running the model.

## Reproducibility notes

- The original runs used each model's default Ollama settings, including temperature, so answers can change slightly between runs. Pass `--temperature 0` if you want more stable results.
- The original notebooks kept only the scores, not each question's answer. Re-running gives results close to the reported ones, but not identical.
- English and Geography had no subject-specific few-shot prompt in the original code. They use the general examiner prompt in `prompts.py`.

## Citation

```bibtex
@inproceedings{oyedare2025jambeval,
  title     = {{JAMB-Eval}: A Benchmark for Assessing Large Language Models Using Nigerian University Entrance Examinations},
  author    = {Oyedare, Feranmi A. and Akinfaderin, Adewale},
  booktitle = {13th Data Science Africa Workshop (DSA 2025)},
  year      = {2025}
}
```

## Data availability

The cleaned question dataset is available for research use on request:
[name] at [email].
