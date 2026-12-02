# Fitness Tracker — Exercise Classification from Wearable Sensor Data

Automatically detect and classify barbell exercises (bench press, squat, deadlift, overhead press, row) and rest periods using data from a **MetaMotion wearable sensor** (accelerometer + gyroscope). Five machine learning models are compared, with **99.38% test accuracy** achieved by XGBoost.

## Features

- **End-to-end pipeline**: raw CSV → outlier removal → feature engineering → model training → visualization
- **5 ML models**: Random Forest, Neural Network (with grid search), XGBoost, LightGBM, and Ensemble Stacking
- **Feature selection**: prunes 116 raw features down to the 30 most important
- **Class imbalance handling**: SMOTE oversampling for balanced training
- **Cross-validation**: 5-fold CV scores reported for every model
- **Learning curves**: train vs validation accuracy plots to diagnose overfitting
- **Rich visualizations**: confusion matrices, per-participant exercise plots, time-series plots

---

## Table of Contents

- [How It Works](#how-it-works)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Results](#results)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## How It Works

The pipeline runs in 5 stages:

```
Raw CSV (187 files)
    │
    ▼
Stage 1 ─ Data Processing ─── Load → merge → resample (200ms)
    │
    ▼
Stage 2 ─ Outlier Removal ─── Chauvenet's criterion (185 removed)
    │
    ▼
Stage 3 ─ Feature Engineering ─ LowPass filter → PCA → temporal stats → FFT → clustering → 116 features
    │
    ▼
Stage 4 ─ Model Training ───── Feature selection (30 best) → SMOTE → GridSearchCV → 5 models → compare
    │
    ▼
Stage 5 ─ Visualization ────── Confusion matrices, learning curves, per-exercise plots
```

---

## Installation

### Prerequisites

- Python 3.8+
- pip

### Setup

```bash
# Clone the repository
git clone https://github.com/vik090/fitness-tracker-ml.git
cd fitness-tracker-ml

# Install dependencies
pip install -r requirements.txt

# Place raw CSV sensor data in:
# data/raw/MetaMotion/
```

---

## Usage

### Run the Full Pipeline

```bash
python src/run_pipeline.py
```

This runs all 5 stages and produces trained models, metrics, and visualizations.

### Run Individual Stages

```bash
# Stage 1: Process raw sensor data (load, merge, resample)
python src/data/make_dataset.py

# Stage 2: Remove outliers (Chauvenet's criterion)
python src/features/remove_outliers.py

# Stage 3: Engineer features (PCA, temporal/FFT, clustering)
python src/features/build_features.py

# Stage 4: Train & compare models (RF, NN, XGBoost, LightGBM, Stacking)
python src/models/train_model.py

# Stage 5: Generate visualizations
python src/visualization/visualize.py
```

---

## Project Structure

```
fitness-tracker-ml/
├── data/
│   ├── raw/MetaMotion/       # Raw CSV sensor files (187 files)
│   └── interim/              # Processed pickle files (3 stages)
├── src/
│   ├── config.py             # All configuration constants
│   ├── utils.py              # Logging & helper utilities
│   ├── run_pipeline.py       # Pipeline orchestrator
│   ├── data/
│   │   └── make_dataset.py   # Stage 1: Load, merge, resample
│   ├── features/
│   │   ├── remove_outliers.py     # Stage 2: Outlier detection
│   │   ├── build_features.py      # Stage 3: Feature engineering
│   │   ├── DataTransformation.py  # LowPass filter + PCA
│   │   ├── TemporalAbstraction.py # Rolling-window features
│   │   └── FrequencyAbstraction.py# FFT-based features
│   ├── models/
│   │   ├── train_model.py         # Stage 4: Train & evaluate
│   │   └── LearningAlgorithms.py  # RF, SVM, KNN, NN, Decision Tree
│   └── visualization/
│       ├── visualize.py           # Stage 5: Generate plots
│       └── plot_settings.py       # Matplotlib style config
├── models/                    # Saved .pkl model files
├── reports/figures/           # Generated visualizations (PNG)
├── requirements.txt
├── environment.yml
└── README.md
```

---

## Dataset

**Source**: MetaMotion wearable sensor worn during barbell training.

| Detail | Value |
|--------|-------|
| Participants | 5 (A, B, C, D, E) |
| Sensor | Accelerometer (12.5 Hz) + Gyroscope (25 Hz) |
| Raw files | 187 CSV files |
| Resampled rows | 9,009 (200ms intervals) |
| Exercises | bench, squat, deadlift, ohp, row |
| Rest periods | sitting + standing |
| Outliers removed | 185 (Chauvenet's criterion) |

---

## Results

### Data Processing Summary

| Metric | Value |
|--------|-------|
| Raw CSV files | 187 |
| Participants | 5 |
| Exercise classes | 6 (bench, squat, dead, ohp, row, rest) |
| Resampled dataset | 9,009 rows × 10 columns |
| Outliers removed | 185 |
| Engineered features | 116 (→ 30 after selection) |
| SMOTE-balanced training set | 3,156 samples (526 per class) |

### ML Improvements

| Improvement | Implementation |
|-------------|---------------|
| Feature Selection | RF importances → top 30 features (84.4% cumulative importance) |
| Class Imbalance | SMOTE oversampling — all classes balanced to 526 |
| NN Grid Search | `hidden_layer_sizes`, `activation`, `max_iter`, `alpha` with 3-fold CV |
| Additional Models | XGBoost, LightGBM, Ensemble Stacking (RF + XGB + LGBM) |
| Cross-Validation | 5-fold CV scores for every model |
| Learning Curves | Train vs validation accuracy for RF, XGBoost, LightGBM |

### Model Performance Comparison

| Model | Test Accuracy | 5-Fold CV Accuracy |
|-------|:------------:|:------------------:|
| **XGBoost** | **99.38%** | 99.37% |
| **LightGBM** | **99.38%** | 99.52% |
| **Ensemble Stacking** | **99.38%** | 99.46% |
| Random Forest | 99.17% | 99.33% |
| Neural Network | 99.17% | 98.23% |

### Evaluation note

These scores are likely optimistic. The data was split at the level of 200 ms windows rather than by participant, so neighbouring windows from the same set can appear in both training and test data, and SMOTE was applied before cross-validation, so synthetic samples can reach the validation folds. Leave-one-participant-out cross-validation with SMOTE inside each training fold (e.g. an imblearn Pipeline) would give a more realistic estimate for unseen users.

### Best Model — XGBoost Details

**Parameters**: `learning_rate=0.1`, `max_depth=3`, `n_estimators=100`

| Exercise | Precision | Recall | F1-Score | Support |
|----------|:--------:|:------:|:--------:|:-------:|
| Bench    | 0.99     | 0.99   | 0.99     | 175     |
| Deadlift | 1.00     | 0.99   | 0.99     | 172     |
| OHP      | 0.99     | 0.98   | 0.99     | 175     |
| Rest     | 0.99     | 1.00   | 1.00     | 128     |
| Row      | 0.99     | 1.00   | 0.99     | 142     |
| Squat    | 1.00     | 1.00   | 1.00     | 175     |
| **Accuracy** | | | **0.99** | **967** |

### Generated Outputs

| File | Description |
|------|-------------|
| `models/random_forest_model.pkl` | Best overall model (XGBoost saved as default) |
| `models/nn_model.pkl` | Neural Network |
| `models/xgb_model.pkl` | XGBoost |
| `models/lgbm_model.pkl` | LightGBM |
| `models/stacking_model.pkl` | Ensemble Stacking |
| `reports/figures/confusion_matrix_*.png` | Confusion matrices for all 5 models |
| `reports/figures/learning_curve_*.png` | Learning curves for RF, XGBoost, LightGBM |
| `reports/figures/* (*).png` | Per-participant, per-exercise acc+gyr plots |

### Pipeline Runtime

| Stage | Time |
|-------|------|
| Data Processing | 3s |
| Outlier Removal | 2s |
| Feature Engineering | ~8 min |
| Model Training (5 models) | ~6.5 min |
| Visualization | 34s |
| **Total** | **~15 min** |

---

## Troubleshooting

### Common Issues

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| No sensor data found | Check files are in `data/raw/MetaMotion/` |
| Low accuracy | Verify CSV column format and sampling rate |
| MemoryError | Close other applications or reduce batch size |
| Import errors | Activate the correct Python environment |

### Reset Pipeline

```bash
# Remove intermediate files and start fresh
Remove-Item -Recurse -Force data/interim/*  # Windows PowerShell
rm -rf data/interim/*                        # Linux / macOS
python src/run_pipeline.py
```

### System Requirements

| Component | Requirement |
|-----------|-------------|
| RAM | 8 GB |
| Storage | 1 GB free |
| CPU | Dual-core (more cores = faster grid search) |
| Python | 3.8+ |

---

## License

MIT License. See [LICENSE](LICENSE) for details.
