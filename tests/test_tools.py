"""
Unit tests for the tool layer. These test the pandas logic directly
(via .func / .invoke on the underlying functions) without calling the
Qwen LLM, so they run offline and fast.
"""
import pandas as pd
import pytest

from app.agent import tools as t
from app.services.session_store import session_store


@pytest.fixture
def session_id():
    df = pd.DataFrame(
        {
            "a": [1, 2, 3, 4, 100],
            "b": [1, 2, None, 4, 5],
            "c": ["x", "y", "x", "x", "z"],
        }
    )
    session = session_store.create(filename="test.csv", df=df)
    yield session.session_id
    session_store.delete(session.session_id)


def test_profile_dataset(session_id):
    result = t.profile_dataset.invoke({"session_id": session_id})
    assert result["n_rows"] == 5
    assert result["n_columns"] == 3
    assert set(result["columns"]) == {"a", "b", "c"}


def test_detect_missing_values(session_id):
    result = t.detect_missing_values.invoke({"session_id": session_id})
    assert result["total_missing_cells"] == 1


def test_detect_duplicates(session_id):
    result = t.detect_duplicates.invoke({"session_id": session_id})
    assert result["duplicate_row_count"] == 0


def test_detect_outliers(session_id):
    result = t.detect_outliers.invoke({"session_id": session_id, "columns": ["a"]})
    assert result["outlier_report"]["a"]["outlier_count"] >= 1


def test_compute_statistics(session_id):
    result = t.compute_statistics.invoke({"session_id": session_id})
    assert "categorical_top_values" in result
    assert "c" in result["categorical_top_values"]


def test_analyze_column_distribution_categorical(session_id):
    result = t.analyze_column_distribution.invoke({"session_id": session_id, "column": "c"})
    assert result["type"] == "categorical"
    assert result["cardinality"] == 3
