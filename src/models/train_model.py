import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, learning_curve
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import sys
from pathlib import Path
from typing import List, Tuple
import itertools
import joblib

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import (
    TEST_SIZE, RANDOM_STATE, INTERIM_DATA_DIR, FEATURES_FILE,
    MODELS_DIR, FIGURES_DIR, MODEL_FILE, CV_FOLDS
)
from utils import setup_logger

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import SMOTE

logger = setup_logger(__name__)

plt.style.use("fivethirtyeight")
plt.rcParams["figure.figsize"] = (20, 5)
plt.rcParams["figure.dpi"] = 100
plt.rcParams["lines.linewidth"] = 2


def plot_confusion_matrix(
    cm: np.ndarray, classes: List[str],
    normalize: bool = False, title: str = "Confusion matrix",
    cmap=plt.cm.Blues
) -> None:
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(10, 10))
    plt.imshow(cm, interpolation="nearest", cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()


def plot_learning_curve(
    estimator, X: pd.DataFrame, y: pd.Series,
    title: str, filename: Path, cv: int = 5
) -> None:
    train_sizes = np.linspace(0.1, 1.0, 10)
    train_sizes_abs, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=-1,
        train_sizes=train_sizes, scoring="accuracy",
        random_state=RANDOM_STATE
    )
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    plt.figure(figsize=(10, 6))
    plt.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.1, color="blue")
    plt.fill_between(train_sizes_abs, test_mean - test_std, test_mean + test_std, alpha=0.1, color="orange")
    plt.plot(train_sizes_abs, train_mean, "o-", color="blue", label="Training accuracy")
    plt.plot(train_sizes_abs, test_mean, "o-", color="orange", label="Validation accuracy")
    plt.xlabel("Training examples")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend(loc="best")
    plt.grid(True)
    plt.savefig(filename)
    logger.info(f"Saved learning curve to {filename}")
    plt.close()


def select_top_features(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_test: pd.DataFrame, n_features: int = 30
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    rf_temp = RandomForestClassifier(
        n_estimators=100, random_state=RANDOM_STATE,
        class_weight="balanced", n_jobs=-1
    )
    rf_temp.fit(X_train, y_train)
    importances = pd.DataFrame({
        "feature": X_train.columns,
        "importance": rf_temp.feature_importances_
    }).sort_values("importance", ascending=False)
    top_features = importances.head(n_features)["feature"].tolist()
    logger.info(f"Selected top {n_features} features from {X_train.shape[1]} total "
                f"(cumulative importance: {importances.head(n_features)['importance'].sum():.3f})")
    return X_train[top_features], X_test[top_features], top_features


def main() -> None:
    models_path = MODELS_DIR
    figures_path = FIGURES_DIR
    models_path.mkdir(exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    input_file = INTERIM_DATA_DIR / FEATURES_FILE
    if not input_file.exists():
        logger.error(f"Input file not found: {input_file}")
        return

    logger.info("Loading data...")
    df = pd.read_pickle(input_file)

    logger.info("Splitting data...")
    df_train = df.drop(["participant", "category", "set", "duration"], axis=1, errors="ignore")
    X = df_train.drop("label", axis=1)
    y = df_train["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    basic_features = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
    square_features = ["acc_r", "gyr_r"]
    pca_features = ["pca_1", "pca_2", "pca_3"]
    time_features = [f for f in df_train.columns if "_temp_" in f]
    freq_features = [f for f in df_train.columns if ("_freq" in f) or ("_pse" in f)]
    cluster_features = ["cluster"]
    feature_set_4 = list(set(
        basic_features + square_features + pca_features +
        time_features + freq_features + cluster_features
    ))
    X_train_all = X_train[feature_set_4]
    X_test_all = X_test[feature_set_4]

    logger.info(f"Total features before selection: {X_train_all.shape[1]}")

    # --- Feature Selection via RF importances ---
    X_train_fs, X_test_fs, top_features = select_top_features(
        X_train_all, y_train, X_test_all, n_features=30
    )

    # --- Apply SMOTE to training set ---
    logger.info("Applying SMOTE to handle class imbalance...")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train_fs, y_train)
    logger.info(f"Training set shape after SMOTE: {X_train_res.shape}")
    logger.info(f"Class distribution after SMOTE: {pd.Series(y_train_res).value_counts().to_dict()}")

    # --- Encode labels for XGBoost compatibility ---
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train_res)
    y_test_enc = le.transform(y_test)
    label_map = dict(zip(le.classes_, range(len(le.classes_))))
    logger.info(f"Label encoding: {label_map}")

    def train_and_eval(model, X_tr, y_tr, X_te, y_te_orig, name, figures_path, cv=CV_FOLDS):
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        acc = accuracy_score(y_te_orig, preds)
        cv_scores = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="accuracy", n_jobs=-1)
        logger.info(f"{name} - Test Accuracy: {acc:.4f}, CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        classes = model.classes_
        cm = confusion_matrix(y_te_orig, preds, labels=classes)
        plot_confusion_matrix(cm, classes, title=f"Confusion Matrix ({name})")
        safe_name = name.lower().replace(" ", "_")
        plt.savefig(figures_path / f"confusion_matrix_{safe_name}.png")
        plt.close()
        return acc

    # =============================================================
    # 1. RANDOM FOREST
    # =============================================================
    logger.info("Training Random Forest with Grid Search...")
    rf_params = {
        "min_samples_leaf": [2, 10, 50, 100],
        "n_estimators": [50, 100],
        "criterion": ["gini", "entropy"],
    }
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1),
        rf_params, cv=CV_FOLDS, scoring="accuracy", n_jobs=-1
    )
    rf_grid.fit(X_train_res, y_train_res)
    best_rf = rf_grid.best_estimator_
    logger.info(f"Best RF params: {rf_grid.best_params_}")
    cv_scores_rf = cross_val_score(best_rf, X_train_res, y_train_res, cv=CV_FOLDS, scoring="accuracy", n_jobs=-1)
    logger.info(f"RF 5-fold CV on SMOTE-train: {cv_scores_rf.mean():.4f} (+/- {cv_scores_rf.std():.4f})")
    rf_acc = train_and_eval(best_rf, X_train_res, y_train_res, X_test_fs, y_test, "Random Forest", figures_path)

    # =============================================================
    # 2. NEURAL NETWORK (with grid search)
    # =============================================================
    logger.info("Training Neural Network with Grid Search...")
    nn_params = {
        "hidden_layer_sizes": [(25,), (100,), (100, 10)],
        "activation": ["logistic", "relu"],
        "max_iter": [500, 1000],
        "alpha": [0.0001, 0.001],
    }
    nn_grid = GridSearchCV(
        MLPClassifier(random_state=RANDOM_STATE, early_stopping=True),
        nn_params, cv=3, scoring="accuracy", n_jobs=-1
    )
    nn_grid.fit(X_train_res, y_train_res)
    best_nn = nn_grid.best_estimator_
    logger.info(f"Best NN params: {nn_grid.best_params_}")
    nn_acc = train_and_eval(best_nn, X_train_res, y_train_res, X_test_fs, y_test, "Neural Network", figures_path, cv=3)
    joblib.dump(best_nn, models_path / "nn_model.pkl")
    logger.info("Saved NN model to models/nn_model.pkl")

    # =============================================================
    # 3. XGBOOST (requires integer-encoded labels)
    # =============================================================
    logger.info("Training XGBoost...")
    xgb_params = {
        "n_estimators": [50, 100],
        "max_depth": [3, 6, 10],
        "learning_rate": [0.01, 0.1],
    }
    xgb_grid = GridSearchCV(
        XGBClassifier(random_state=RANDOM_STATE, eval_metric="mlogloss", n_jobs=-1),
        xgb_params, cv=CV_FOLDS, scoring="accuracy", n_jobs=-1
    )
    xgb_grid.fit(X_train_res, y_train_enc)
    best_xgb = xgb_grid.best_estimator_
    logger.info(f"Best XGBoost params: {xgb_grid.best_params_}")
    xgb_preds_enc = best_xgb.predict(X_test_fs)
    xgb_preds = le.inverse_transform(xgb_preds_enc)
    xgb_acc = accuracy_score(y_test, xgb_preds)
    cv_scores_xgb = cross_val_score(best_xgb, X_train_res, y_train_enc, cv=CV_FOLDS, scoring="accuracy", n_jobs=-1)
    logger.info(f"XGBoost - Test Accuracy: {xgb_acc:.4f}, CV Accuracy: {cv_scores_xgb.mean():.4f} (+/- {cv_scores_xgb.std():.4f})")
    classes = le.classes_
    cm = confusion_matrix(y_test, xgb_preds, labels=classes)
    plot_confusion_matrix(cm, classes, title="Confusion Matrix (XGBoost)")
    plt.savefig(figures_path / "confusion_matrix_xgboost.png")
    plt.close()
    joblib.dump(best_xgb, models_path / "xgb_model.pkl")
    logger.info("Saved XGBoost model to models/xgb_model.pkl")

    # =============================================================
    # 4. LIGHTGBM
    # =============================================================
    logger.info("Training LightGBM...")
    lgbm_params = {
        "n_estimators": [50, 100],
        "num_leaves": [31, 63],
        "learning_rate": [0.01, 0.1],
        "class_weight": ["balanced"],
    }
    lgbm_grid = GridSearchCV(
        LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_jobs=-1),
        lgbm_params, cv=CV_FOLDS, scoring="accuracy", n_jobs=-1
    )
    lgbm_grid.fit(X_train_res, y_train_res)
    best_lgbm = lgbm_grid.best_estimator_
    logger.info(f"Best LightGBM params: {lgbm_grid.best_params_}")
    lgbm_acc = train_and_eval(best_lgbm, X_train_res, y_train_res, X_test_fs, y_test, "LightGBM", figures_path)
    joblib.dump(best_lgbm, models_path / "lgbm_model.pkl")
    logger.info("Saved LightGBM model to models/lgbm_model.pkl")

    # =============================================================
    # 5. ENSEMBLE STACKING
    # =============================================================
    logger.info("Training Ensemble Stacking Classifier...")
    stack_estimators = [
        ("rf", RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1)),
        ("xgb", XGBClassifier(random_state=RANDOM_STATE, eval_metric="mlogloss", n_jobs=-1)),
        ("lgbm", LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_jobs=-1)),
    ]
    stack = StackingClassifier(
        estimators=stack_estimators,
        final_estimator=RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1),
        cv=CV_FOLDS, n_jobs=-1
    )
    stack.fit(X_train_res, y_train_enc)
    stack_preds_enc = stack.predict(X_test_fs)
    stack_preds = le.inverse_transform(stack_preds_enc)
    stack_acc = accuracy_score(y_test, stack_preds)
    cv_scores_stack = cross_val_score(stack, X_train_res, y_train_enc, cv=CV_FOLDS, scoring="accuracy", n_jobs=-1)
    logger.info(f"Ensemble Stacking - Test Accuracy: {stack_acc:.4f}, CV Accuracy: {cv_scores_stack.mean():.4f} (+/- {cv_scores_stack.std():.4f})")
    cm = confusion_matrix(y_test, stack_preds, labels=classes)
    plot_confusion_matrix(cm, classes, title="Confusion Matrix (Ensemble Stacking)")
    plt.savefig(figures_path / "confusion_matrix_ensemble_stacking.png")
    plt.close()
    joblib.dump(stack, models_path / "stacking_model.pkl")
    logger.info("Saved Stacking model to models/stacking_model.pkl")

    # =============================================================
    # COMPARISON SUMMARY
    # =============================================================
    results = {
        "Random Forest": rf_acc,
        "Neural Network": nn_acc,
        "XGBoost": xgb_acc,
        "LightGBM": lgbm_acc,
        "Ensemble Stacking": stack_acc,
    }
    best_model_name = max(results, key=results.get)
    best_model_map = {
        "Random Forest": best_rf,
        "Neural Network": best_nn,
        "XGBoost": best_xgb,
        "LightGBM": best_lgbm,
        "Ensemble Stacking": stack,
    }
    logger.info("=" * 60)
    logger.info("MODEL COMPARISON SUMMARY")
    logger.info("=" * 60)
    for name, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
        logger.info(f"  {name:20s}: {acc:.4f}")
    logger.info("=" * 60)
    logger.info(f"Best model: {best_model_name} ({results[best_model_name]:.4f})")

    best_model = best_model_map[best_model_name]
    model_filename = models_path / MODEL_FILE
    joblib.dump(best_model, model_filename)
    logger.info(f"Best model saved to {model_filename}")

    # --- Learning Curves for top 3 models ---
    logger.info("Plotting learning curves...")
    plot_learning_curve(best_rf, X_train_res, y_train_res,
                        "Learning Curve - Random Forest", figures_path / "learning_curve_rf.png", cv=3)
    plot_learning_curve(best_xgb, X_train_res, y_train_enc,
                        "Learning Curve - XGBoost", figures_path / "learning_curve_xgb.png", cv=3)
    plot_learning_curve(best_lgbm, X_train_res, y_train_res,
                        "Learning Curve - LightGBM", figures_path / "learning_curve_lgbm.png", cv=3)

    best_preds = best_model.predict(X_test_fs)
    if isinstance(best_preds[0], (int, np.integer)):
        best_preds = le.inverse_transform(best_preds)
    logger.info(f"Classification Report (Best: {best_model_name}):")
    logger.info("\n" + classification_report(y_test, best_preds))


if __name__ == "__main__":
    main()
