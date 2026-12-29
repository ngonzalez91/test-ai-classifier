"""Measure the classifier's accuracy against the expected labels, and optionally with an LLM judge.

    python evaluate.py                 compare output/predictions.csv with the expected labels (no API calls)
    python evaluate.py --judge         also have an LLM judge each prediction
    python evaluate.py --check-judge   give the judge wrong categories, to see that it rejects them
"""

import sys
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import TextEvals

from classifier import Category
from judge import correctness_judge

OUTPUT_DIR = Path(__file__).parent / "output"
PREDICTIONS_PATH = OUTPUT_DIR / "predictions.csv"


def wrong_category(category: str) -> str:
    names = [c.value for c in Category]
    return names[(names.index(category) + 1) % len(names)]


def score_labels(predictions: pd.DataFrame) -> None:
    """Print accuracy against the expected labels. A row with no prediction counts as wrong."""
    expected = predictions["expected_category"]
    predicted = predictions["predicted_category"].fillna("(none)")
    match = expected == predicted

    print(f"Accuracy against expected labels: {match.sum()}/{len(match)} = {match.mean():.1%}")
    failed = (predicted == "(none)").sum()
    if failed:
        print(f"{failed} rows have no prediction and count as wrong")

    if "kind" in predictions:
        print("\nBy kind of case:")
        for kind, group in match.groupby(predictions["kind"], sort=False):
            print(f"  {kind:<12} {group.sum()}/{len(group)}")

    print("\nConfusion matrix (rows: expected, columns: predicted):")
    print(pd.crosstab(expected, predicted).to_string())

    if not match.all():
        print("\nMismatches:")
        for case in predictions[~match].itertuples():
            print(f"  case {case.id}: expected {case.expected_category}, got {predicted[case.Index]}: {case.text}")


def judge_predictions(predictions: pd.DataFrame, check_judge: bool) -> None:
    data = predictions[predictions["predicted_category"].notna()].reset_index(drop=True)
    if data.empty:
        raise SystemExit("No predictions to judge.")
    if check_judge:
        data["predicted_category"] = data["predicted_category"].map(wrong_category)

    data["judge_input"] = (
        "Support case: " + data["text"] + "\nAssigned category: " + data["predicted_category"]
    )

    dataset = Dataset.from_pandas(
        data[["judge_input"]],
        data_definition=DataDefinition(text_columns=["judge_input"]),
        descriptors=[correctness_judge("judge_input")],
    )
    judged = dataset.as_dataframe()
    verdict_column = "judge"
    reasoning_column = "judge judge_reasoning"
    data["judge_verdict"] = judged[verdict_column].values
    data["judge_reasoning"] = judged[reasoning_column].values
    data = data.drop(columns=["judge_input", "error"])

    name = "judge_check" if check_judge else "judged"
    data.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    Report([TextEvals()]).run(dataset).save_html(str(OUTPUT_DIR / f"{name}_report.html"))

    correct = (data["judge_verdict"] == "CORRECT").sum()
    print(f"\nJudge verdicts: {data['judge_verdict'].value_counts().to_dict()}")
    if check_judge:
        print(f"The judge accepted {correct}/{len(data)} wrong categories")
    else:
        # Rows with no prediction are not sent to the judge, but still count as wrong.
        total = len(predictions)
        print(f"Accuracy according to the judge: {correct}/{total} = {correct / total:.1%}")
        match = data["predicted_category"] == data["expected_category"]
        agree = (match == (data["judge_verdict"] == "CORRECT")).sum()
        print(f"Judge agrees with the expected labels on {agree}/{len(data)} judged cases")

    print(f"\nSaved {name}.csv and {name}_report.html in {OUTPUT_DIR}")


def main() -> None:
    check_judge = "--check-judge" in sys.argv[1:]
    if not PREDICTIONS_PATH.exists():
        raise SystemExit("No predictions found. Run main.py first.")

    predictions = pd.read_csv(PREDICTIONS_PATH)
    if not check_judge:
        score_labels(predictions)
    if check_judge or "--judge" in sys.argv[1:]:
        judge_predictions(predictions, check_judge)


if __name__ == "__main__":
    main()
