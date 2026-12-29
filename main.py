"""Classify every case in data/support_cases.csv and save the predictions."""

from pathlib import Path

import anthropic
import pandas as pd
from pydantic import ValidationError

from classifier import ClassificationError, classify

ROOT = Path(__file__).parent
INPUT_PATH = ROOT / "data" / "support_cases.csv"
OUTPUT_PATH = ROOT / "output" / "predictions.csv"


def classify_cases(client: anthropic.Anthropic, cases: pd.DataFrame) -> pd.DataFrame:
    predictions = []
    reasonings = []
    errors = []

    for number, case in enumerate(cases.itertuples(), start=1):
        category, reasoning, error = "", "", ""
        try:
            result = classify(client, case.text)
            category, reasoning = result.category.value, result.reasoning
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError):
            raise  # every other row would fail the same way
        except (anthropic.APIError, ClassificationError, ValidationError) as exc:
            error = f"{type(exc).__name__}: {exc}"

        predictions.append(category)
        reasonings.append(reasoning)
        errors.append(error)
        print(f"[{number}/{len(cases)}] case {case.id}: {category or error}")

    return cases.assign(predicted_category=predictions, reasoning=reasonings, error=errors)


def main() -> None:
    cases = pd.read_csv(INPUT_PATH)

    try:
        results = classify_cases(anthropic.Anthropic(), cases)
    except (anthropic.AnthropicError, TypeError) as exc:
        # The SDK raises TypeError when it finds no credentials at all.
        if isinstance(exc, TypeError) and "authentication" not in str(exc):
            raise
        raise SystemExit(
            f"Could not call the Claude API: {exc}\n"
            "Run `ant auth login` or set ANTHROPIC_API_KEY (see README.md)."
        )

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    failed = (results["error"] != "").sum()
    print(f"\nSaved {len(results)} rows to {OUTPUT_PATH} ({failed} failed)")


if __name__ == "__main__":
    main()
