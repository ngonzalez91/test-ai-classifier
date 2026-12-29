# Support case classifier

Classifies support cases as `billing`, `technical`, `account`, `feature_request` or `other` with Claude Haiku 5.5.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Sign in

Use one of these. API usage is billed to your Claude Console organization.

- Browser sign-in (Console account, separate from claude.ai):
  ```bash
  brew install anthropics/tap/ant
  ant auth login
  ```
- Or set an API key in your terminal: `export ANTHROPIC_API_KEY=...`

## Run

```bash
.venv/bin/python main.py
```

Reads `data/support_cases.csv` (`id, text, expected_category, kind`) and writes `output/predictions.csv`, which adds `predicted_category`, `reasoning` (the model's short explanation of its choice) and `error`.

## Evaluate

```bash
.venv/bin/python evaluate.py                 # compare with expected labels, no API calls
.venv/bin/python evaluate.py --judge         # also judge each prediction
.venv/bin/python evaluate.py --check-judge   # feed the judge wrong categories on purpose
```

The label comparison prints accuracy overall and by `kind` of case, a confusion matrix and the mismatches. A case with no prediction counts as wrong.

With `--judge`, Claude Opus 5.5 judges each prediction as `CORRECT`, `INCORRECT` or `UNKNOWN`, without seeing the expected label. Results go to `output/judged.csv` and `output/judged_report.html` (Evidently). `pandas` is held below 3 because Evidently 0.7.23 fails to import with it.
