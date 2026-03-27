# Multi-Omics Toxicity Prediction Pipeline

**POC for: MRC Toxicology Unit, University of Cambridge — Bioinformatician (PU49139)**

This proof-of-concept demonstrates the core computational bioinformatics skills required for the MRC Toxicology Unit Bioinformatician role: building ML-based toxicity prediction pipelines for nucleic acid-dependent therapeutics (siRNA, ASO, mRNA) using multi-omics data integration.

---

## What This Demonstrates

| Skill | Implementation |
|-------|---------------|
| ML model development for toxicity prediction | Random Forest classifier (scikit-learn) trained on multi-omics compound screen data |
| Multi-omics data integration | Merged transcriptomics (gene expression), cell viability, and imaging feature data |
| Quality control pipeline | Automated QC checks: missing values, viability range, class balance, duplicates |
| Missing data imputation | SimpleImputer (mean strategy) integrated into ML preprocessing |
| Feature importance analysis | RF feature importance ranking across 50+ gene expression + imaging features |
| Database design (MySQL/SQL) | SQLite schema: compounds, imaging_features, qc_log, model_results tables |
| Python pipeline automation | Modular, reproducible pipeline with full data flow from generation to storage |
| Data visualisation | Interactive Streamlit dashboard with Plotly charts |
| Unix/Linux & Git | Shell-compatible, version-controlled repository |

---

## Pipeline Architecture

```
generate_omics_screen()     → 200 compounds × (siRNA/ASO/mRNA/control) × 50 gene expression features
generate_imaging_features() → cell count, nuclear area, cytoplasm intensity, organelle fragmentation
run_qc_pipeline()           → 4 automated QC checks (PASS/FAIL)
train_toxicity_model()      → RandomForest classifier → accuracy, precision, recall, F1 + feature importances
init_db() / populate_db()   → SQLite storage (4 tables)
app.py (Streamlit)          → Interactive dashboard + SQL analytics explorer
```

---

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run Streamlit dashboard
streamlit run app.py

# Or run the pipeline directly
python sample_data.py

# Run tests
python -m pytest tests/ -v
```

---

## Alignment with MRC Prosperity Partnership

The MRC Toxicology Unit's £3.4M Prosperity Partnership with AstraZeneca and the CRUK Scotland Institute focuses on developing computational algorithms to predict toxicities of nucleic acid-dependent therapeutics. This POC directly mirrors that objective:

- **siRNA, ASO, mRNA compound classes** modelled explicitly
- **Multi-omics data integration** (transcriptomics + cell assays + imaging) as described in the JD
- **ML toxicity classification** with feature importance — identifying which omics features drive toxic phenotypes
- **Database design and SQL analytics** — MySQL-compatible schema for compound screen data management
- **Pipeline automation** — reproducible, modular Python code aligned with standalone software package development

---

## Project Structure

```
POC_Project/
├── sample_data.py       — Data generation, ML training, DB management
├── app.py               — Streamlit dashboard
├── requirements.txt     — Python dependencies
├── README.md            — This file
└── tests/
    └── test_pipeline.py — pytest unit tests (10 tests)
```

---

*Pallavi Dasaraju | p.dasaraju78@gmail.com | github.com/pallavidasaraju*
