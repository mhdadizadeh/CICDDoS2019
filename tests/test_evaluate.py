from pathlib import Path

import pytest

from evaluate import evaluate

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_binary_smoke():
    result = evaluate(EXAMPLES / "train.csv", EXAMPLES / "test.csv")
    assert result["accuracy"] == 1
    assert result["features"] == ["Flow Duration", "Total Fwd Packets"]
    assert result["confusion_matrix"] == [[2, 0], [0, 2]]


def test_multiclass_reports_unseen_labels(tmp_path):
    trial = tmp_path / "test.csv"
    trial.write_text(
        "Flow Duration,Total Fwd Packets,Label\n109,11,Unseen\n",
        encoding="utf-8",
    )
    result = evaluate(EXAMPLES / "train.csv", trial, mode="multiclass")
    assert result["test_only_labels"] == ["Unseen"]
    assert result["classification_report"]["Unseen"]["recall"] == 0


def test_reject_same_file():
    path = EXAMPLES / "train.csv"
    with pytest.raises(ValueError, match="separate CSV"):
        evaluate(path, path)


def test_missing_feature(tmp_path):
    trial = tmp_path / "test.csv"
    trial.write_text("Flow Duration,Label\n12,BENIGN\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing training features"):
        evaluate(EXAMPLES / "train.csv", trial)


def test_missing_labels(tmp_path):
    trial = tmp_path / "test.csv"
    trial.write_text("Flow Duration,Label\n12,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="nonempty Label"):
        evaluate(EXAMPLES / "train.csv", trial)


def test_test_only_columns_not_used(tmp_path):
    trial = tmp_path / "test.csv"
    trial.write_text(
        "Flow Duration,Total Fwd Packets,Label,Extra\ninf,11,ExampleA,99\n",
        encoding="utf-8",
    )
    assert evaluate(EXAMPLES / "train.csv", trial)["features"] == [
        "Flow Duration",
        "Total Fwd Packets",
    ]


def test_malformed_row(tmp_path):
    trial = tmp_path / "test.csv"
    trial.write_text("Flow Duration,Label\n12,BENIGN,extra\n", encoding="utf-8")
    with pytest.raises(ValueError, match="wrong number of fields"):
        evaluate(EXAMPLES / "train.csv", trial)
