# Data

The question files are **not** in this repository. UTME past questions are
material of the Joint Admissions and Matriculation Board (JAMB), so the
cleaned dataset is shared for research use on request: contact [name] at [email].

## Layout

Put the files you receive here, with these names:

```
data/
├── text/
│   ├── english.csv       # 881 questions, 1994–2004 (732 standard + 149 comprehension)
│   ├── accounting.csv    # 102 questions, 2001–2005
│   ├── physics.csv       # 386 questions, 2004–2013
│   └── geography.csv     # 270 questions, 2001–2012
├── image/
│   ├── accounting.csv    # 90 questions
│   ├── physics.csv       # 40 questions (39 evaluated)
│   └── geography.csv     # 73 questions
└── raw/                  # source .docx files, only needed for notebooks 01–02
```

Everything under `data/` except this README is ignored by git.

## Columns

| column | description |
|---|---|
| `Question` / `question` | question text (comprehension questions include the passage) |
| `Options` / `options` | list of options as text, e.g. `['A: Speed', 'B: Distance', ...]` |
| `Correct Answer` / `correct_answer` | `A`, `B`, `C` or `D` |
| `Year` | exam year |
| `image_base64` | image sets only: the diagram, map or table as a base64 JPEG/PNG |

The loader in `src/jambeval/data.py` accepts either column style.
