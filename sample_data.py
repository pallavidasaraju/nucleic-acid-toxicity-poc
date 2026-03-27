"""
sample_data.py — Multi-Omics Toxicity Prediction Pipeline
MRC Toxicology Unit Cambridge — Bioinformatician POC

Generates synthetic multi-omics compound screen data, trains a Random Forest
toxicity classifier, runs QC pipeline, and manages SQLite data storage.
"""

import sqlite3
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.impute import SimpleImputer

DB_PATH = "toxicity_pipeline.db"

COMPOUND_CLASSES = ["siRNA", "ASO", "mRNA", "control"]


def generate_omics_screen(n_compounds: int = 200, n_genes: int = 50, random_seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic multi-omics screen data for nucleic acid therapeutic compounds.

    Returns a DataFrame with:
    - compound_id (str): unique compound identifier
    - compound_class (str): siRNA / ASO / mRNA / control
    - gene_* (float): gene expression values for n_genes genes
    - viability_score (float): cell viability (0.0 - 1.0)
    - toxicity_label (int): 0 = non-toxic, 1 = toxic
    """
    rng = np.random.default_rng(random_seed)

    compound_ids = [f"CPND_{i:04d}" for i in range(1, n_compounds + 1)]
    compound_classes = rng.choice(COMPOUND_CLASSES, size=n_compounds)

    # Generate gene expression features — toxic compounds show perturbed expression
    gene_cols = {f"gene_{i:02d}": rng.normal(loc=0.0, scale=1.0, size=n_compounds) for i in range(1, n_genes + 1)}

    # Cell viability: toxic compounds have lower viability
    viability_scores = rng.uniform(0.1, 1.0, size=n_compounds)

    # Toxicity label: correlates with low viability + high gene perturbation
    base_tox_prob = (1.0 - viability_scores) * 0.8
    # Nucleic acid classes slightly more toxic than control
    class_modifier = np.where(compound_classes == "control", -0.1, 0.1)
    tox_prob = np.clip(base_tox_prob + class_modifier, 0.05, 0.95)
    toxicity_labels = rng.binomial(1, tox_prob)

    df = pd.DataFrame({"compound_id": compound_ids, "compound_class": compound_classes, **gene_cols, "viability_score": viability_scores.round(4), "toxicity_label": toxicity_labels})

    return df


def generate_imaging_features(compounds: pd.DataFrame, random_seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic imaging features for each compound.

    Returns a DataFrame with:
    - compound_id (str): matches omics screen
    - cell_count (int): number of cells imaged
    - nuclear_area_mean (float): mean nuclear area (pixels)
    - cytoplasm_intensity (float): mean cytoplasm fluorescence intensity
    - organelle_fragmentation_score (float): fragmentation index (0-1)
    """
    rng = np.random.default_rng(random_seed + 1)
    n = len(compounds)

    # Toxic compounds show lower cell count, smaller nuclei, higher fragmentation
    tox = compounds["toxicity_label"].values

    cell_counts = rng.integers(50, 300, size=n) - (tox * rng.integers(20, 100, size=n))
    cell_counts = np.clip(cell_counts, 10, 300)

    nuclear_area = rng.normal(150.0, 20.0, size=n) - (tox * rng.normal(30.0, 10.0, size=n))
    nuclear_area = np.clip(nuclear_area, 50.0, 250.0)

    cytoplasm_intensity = rng.uniform(0.3, 1.0, size=n) + (tox * rng.uniform(0.0, 0.3, size=n))
    cytoplasm_intensity = np.clip(cytoplasm_intensity, 0.1, 1.5)

    fragmentation = rng.uniform(0.0, 0.4, size=n) + (tox * rng.uniform(0.2, 0.5, size=n))
    fragmentation = np.clip(fragmentation, 0.0, 1.0)

    df = pd.DataFrame({"compound_id": compounds["compound_id"].values, "cell_count": cell_counts.astype(int), "nuclear_area_mean": nuclear_area.round(2), "cytoplasm_intensity": cytoplasm_intensity.round(4), "organelle_fragmentation_score": fragmentation.round(4)})

    return df


def run_qc_pipeline(omics_df: pd.DataFrame) -> pd.DataFrame:
    """
    Run quality control checks on the multi-omics screen data.

    Returns a DataFrame with columns:
    - check_name (str): name of the QC check
    - result (str): PASS or FAIL
    - count (int): relevant count for the check
    """
    checks = []

    # 1. Missing values check
    missing_count = int(omics_df.isnull().sum().sum())
    checks.append({"check_name": "missing_values_check", "result": "PASS" if missing_count == 0 else "FAIL", "count": missing_count})

    # 2. Viability range check (all values should be 0-1)
    out_of_range = int(((omics_df["viability_score"] < 0.0) | (omics_df["viability_score"] > 1.0)).sum())
    checks.append({"check_name": "viability_range_check", "result": "PASS" if out_of_range == 0 else "FAIL", "count": out_of_range})

    # 3. Class balance check (no single class > 60% of data)
    class_counts = omics_df["compound_class"].value_counts()
    max_class_pct = float(class_counts.max() / len(omics_df))
    checks.append({"check_name": "class_balance_check", "result": "PASS" if max_class_pct <= 0.60 else "FAIL", "count": int(class_counts.max())})

    # 4. Duplicate compounds check
    dup_count = int(omics_df["compound_id"].duplicated().sum())
    checks.append({"check_name": "duplicate_compounds_check", "result": "PASS" if dup_count == 0 else "FAIL", "count": dup_count})

    return pd.DataFrame(checks)


def train_toxicity_model(omics_df: pd.DataFrame, imaging_df: pd.DataFrame) -> dict:
    """
    Train a Random Forest toxicity classifier on merged multi-omics + imaging data.

    Returns a dict with:
    - model: fitted RandomForestClassifier
    - feature_importances: DataFrame with columns [feature, importance]
    - accuracy, precision, recall, f1_score: float metrics
    """
    # Merge omics + imaging features
    merged = omics_df.merge(imaging_df, on="compound_id", how="inner")

    feature_cols = [c for c in merged.columns if c not in ["compound_id", "compound_class", "toxicity_label"]]
    X = merged[feature_cols].values
    y = merged["toxicity_label"].values

    # Impute any missing values
    imputer = SimpleImputer(strategy="mean")
    X = imputer.fit_transform(X)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Train Random Forest
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    # Feature importances
    importance_df = pd.DataFrame({"feature": feature_cols, "importance": clf.feature_importances_}).sort_values("importance", ascending=False).reset_index(drop=True)

    return {
        "model": clf,
        "feature_importances": importance_df,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
    }


def init_db(db_path: str = DB_PATH) -> sqlite3.Connection:
    """
    Initialise SQLite database with multi-omics pipeline schema.

    Tables: compounds, imaging_features, qc_log, model_results
    Returns sqlite3 connection.
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.executescript("""
        CREATE TABLE IF NOT EXISTS compounds (
            compound_id TEXT PRIMARY KEY,
            compound_class TEXT NOT NULL,
            viability_score REAL NOT NULL,
            toxicity_label INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS imaging_features (
            compound_id TEXT PRIMARY KEY,
            cell_count INTEGER,
            nuclear_area_mean REAL,
            cytoplasm_intensity REAL,
            organelle_fragmentation_score REAL,
            FOREIGN KEY (compound_id) REFERENCES compounds(compound_id)
        );

        CREATE TABLE IF NOT EXISTS qc_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            check_name TEXT NOT NULL,
            result TEXT NOT NULL,
            count INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS model_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            metric_name TEXT NOT NULL,
            value REAL NOT NULL
        );
    """)

    conn.commit()
    return conn


def populate_db(conn: sqlite3.Connection, compounds: pd.DataFrame, imaging: pd.DataFrame, qc: pd.DataFrame, model_results_df: pd.DataFrame) -> None:
    """
    Populate the database with pipeline outputs.

    model_results_df should have columns: metric_name, value
    """
    cursor = conn.cursor()

    # Clear existing data
    cursor.executescript("""
        DELETE FROM model_results;
        DELETE FROM qc_log;
        DELETE FROM imaging_features;
        DELETE FROM compounds;
    """)

    # Insert compounds
    for _, row in compounds.iterrows():
        cursor.execute(
            "INSERT OR REPLACE INTO compounds (compound_id, compound_class, viability_score, toxicity_label) VALUES (?, ?, ?, ?)",
            (row["compound_id"], row["compound_class"], float(row["viability_score"]), int(row["toxicity_label"]))
        )

    # Insert imaging features
    for _, row in imaging.iterrows():
        cursor.execute(
            "INSERT OR REPLACE INTO imaging_features (compound_id, cell_count, nuclear_area_mean, cytoplasm_intensity, organelle_fragmentation_score) VALUES (?, ?, ?, ?, ?)",
            (row["compound_id"], int(row["cell_count"]), float(row["nuclear_area_mean"]), float(row["cytoplasm_intensity"]), float(row["organelle_fragmentation_score"]))
        )

    # Insert QC log
    for _, row in qc.iterrows():
        cursor.execute(
            "INSERT INTO qc_log (check_name, result, count) VALUES (?, ?, ?)",
            (row["check_name"], row["result"], int(row["count"]))
        )

    # Insert model results
    for _, row in model_results_df.iterrows():
        cursor.execute(
            "INSERT INTO model_results (metric_name, value) VALUES (?, ?)",
            (row["metric_name"], float(row["value"]))
        )

    conn.commit()


def setup_demo() -> tuple:
    """
    Run the full pipeline demo.

    Returns: (compounds, imaging, qc, model_results_df)
    """
    compounds = generate_omics_screen(n_compounds=200, n_genes=50)
    imaging = generate_imaging_features(compounds)
    qc = run_qc_pipeline(compounds)
    results = train_toxicity_model(compounds, imaging)

    model_results_df = pd.DataFrame([
        {"metric_name": "accuracy", "value": results["accuracy"]},
        {"metric_name": "precision", "value": results["precision"]},
        {"metric_name": "recall", "value": results["recall"]},
        {"metric_name": "f1_score", "value": results["f1_score"]},
    ])

    conn = init_db(DB_PATH)
    populate_db(conn, compounds, imaging, qc, model_results_df)
    conn.close()

    return compounds, imaging, qc, model_results_df


if __name__ == "__main__":
    print("Running multi-omics toxicity prediction pipeline demo...")
    compounds, imaging, qc, model_results = setup_demo()
    print(f"Compounds generated: {len(compounds)}")
    print(f"Imaging features generated: {len(imaging)}")
    print(f"\nQC Results:")
    print(qc.to_string(index=False))
    print(f"\nModel Results:")
    print(model_results.to_string(index=False))
    print(f"\nDatabase saved to: {DB_PATH}")
