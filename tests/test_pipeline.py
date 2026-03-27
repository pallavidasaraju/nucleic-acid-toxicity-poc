"""
test_pipeline.py — pytest unit tests for multi-omics toxicity prediction pipeline
MRC Toxicology Unit Cambridge Bioinformatician POC
"""

import os
import sqlite3
import sys

import pandas as pd
import pytest

# Add parent directory to path so we can import sample_data
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sample_data import (
    DB_PATH,
    generate_imaging_features,
    generate_omics_screen,
    init_db,
    populate_db,
    run_qc_pipeline,
    setup_demo,
    train_toxicity_model,
)

# ---- Fixtures ----

@pytest.fixture(scope="module")
def omics_df():
    return generate_omics_screen(n_compounds=200, n_genes=50)


@pytest.fixture(scope="module")
def imaging_df(omics_df):
    return generate_imaging_features(omics_df)


@pytest.fixture(scope="module")
def qc_df(omics_df):
    return run_qc_pipeline(omics_df)


@pytest.fixture(scope="module")
def model_results(omics_df, imaging_df):
    return train_toxicity_model(omics_df, imaging_df)


@pytest.fixture(scope="module")
def demo_data():
    return setup_demo()


@pytest.fixture(scope="module")
def db_conn(tmp_path_factory):
    db_path = str(tmp_path_factory.mktemp("db") / "test_tox.db")
    conn = init_db(db_path)
    return conn, db_path


# ---- Tests ----

def test_omics_screen_count(omics_df):
    """Omics screen should generate exactly 200 compounds."""
    assert len(omics_df) == 200, f"Expected 200 compounds, got {len(omics_df)}"


def test_omics_screen_schema(omics_df):
    """Omics screen DataFrame must have all required columns."""
    required = {"compound_id", "compound_class", "viability_score", "toxicity_label"}
    gene_cols = {c for c in omics_df.columns if c.startswith("gene_")}
    assert required.issubset(set(omics_df.columns)), f"Missing columns: {required - set(omics_df.columns)}"
    assert len(gene_cols) == 50, f"Expected 50 gene columns, got {len(gene_cols)}"


def test_compound_ids_unique(omics_df):
    """All compound IDs must be unique."""
    assert omics_df["compound_id"].is_unique, "Duplicate compound IDs detected"


def test_toxicity_labels_binary(omics_df):
    """Toxicity labels must only be 0 or 1."""
    unique_labels = set(omics_df["toxicity_label"].unique())
    assert unique_labels.issubset({0, 1}), f"Non-binary toxicity labels found: {unique_labels}"


def test_imaging_features_generated(imaging_df, omics_df):
    """Imaging features must be generated for all compounds."""
    assert len(imaging_df) == len(omics_df), f"Imaging count {len(imaging_df)} != compound count {len(omics_df)}"
    required_cols = {"compound_id", "cell_count", "nuclear_area_mean", "cytoplasm_intensity", "organelle_fragmentation_score"}
    assert required_cols.issubset(set(imaging_df.columns)), f"Missing imaging columns: {required_cols - set(imaging_df.columns)}"


def test_qc_pipeline_results(qc_df):
    """QC pipeline must return check_name and result columns with valid PASS/FAIL values."""
    assert "check_name" in qc_df.columns, "QC DataFrame missing 'check_name' column"
    assert "result" in qc_df.columns, "QC DataFrame missing 'result' column"
    assert "count" in qc_df.columns, "QC DataFrame missing 'count' column"
    invalid_results = set(qc_df["result"].unique()) - {"PASS", "FAIL"}
    assert not invalid_results, f"Invalid QC result values: {invalid_results}"
    assert len(qc_df) >= 4, f"Expected at least 4 QC checks, got {len(qc_df)}"


def test_model_trains_successfully(model_results):
    """Model must train and return accuracy between 0 and 1."""
    acc = model_results["accuracy"]
    assert 0.0 <= acc <= 1.0, f"Accuracy out of range: {acc}"
    assert model_results["precision"] >= 0.0
    assert model_results["recall"] >= 0.0
    assert model_results["f1_score"] >= 0.0


def test_feature_importances_generated(model_results):
    """Feature importances must be returned as DataFrame with feature and importance columns."""
    fi = model_results["feature_importances"]
    assert isinstance(fi, pd.DataFrame), "feature_importances must be a DataFrame"
    assert "feature" in fi.columns, "Missing 'feature' column in feature_importances"
    assert "importance" in fi.columns, "Missing 'importance' column in feature_importances"
    assert len(fi) > 0, "feature_importances is empty"
    # Importances should sum to ~1.0
    total_importance = fi["importance"].sum()
    assert abs(total_importance - 1.0) < 0.01, f"Feature importances don't sum to 1.0: {total_importance}"


def test_db_schema(db_conn):
    """Database must have all 4 required tables."""
    conn, _ = db_conn
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = {row[0] for row in cursor.fetchall()}
    required_tables = {"compounds", "imaging_features", "qc_log", "model_results"}
    assert required_tables.issubset(tables), f"Missing tables: {required_tables - tables}"


def test_db_compound_count(demo_data, tmp_path):
    """Database must contain all 200 compounds after setup_demo."""
    # Use a fresh db for this test
    import importlib
    import sample_data as sd

    test_db = str(tmp_path / "test_demo.db")
    original_path = sd.DB_PATH

    # Temporarily override DB_PATH
    sd.DB_PATH = test_db
    compounds, imaging, qc, model_results_df = sd.setup_demo()
    sd.DB_PATH = original_path

    conn = sqlite3.connect(test_db)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM compounds;")
    count = cursor.fetchone()[0]
    conn.close()

    assert count == 200, f"Expected 200 compounds in DB, got {count}"
