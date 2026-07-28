"""
Configuration file for the Fitness Tracker project.
Centralizes all parameters and settings.
"""

from pathlib import Path

# Project structure
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "MetaMotion"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_DIR / "models"
FIGURES_DIR = PROJECT_DIR / "reports" / "figures"

# Data processing parameters
SAMPLING_FREQUENCY = 1000 / 200  # 5Hz
RESAMPLING_RULE = "200ms"

# Sensor columns
ACCELEROMETER_COLUMNS = ["acc_x", "acc_y", "acc_z"]
GYROSCOPE_COLUMNS = ["gyr_x", "gyr_y", "gyr_z"]
PREDICTOR_COLUMNS = ACCELEROMETER_COLUMNS + GYROSCOPE_COLUMNS

# Outlier detection
OUTLIER_METHOD = "chauvenet"  # Options: 'iqr', 'chauvenet', 'lof'
CHAUVENET_C = 2
LOF_NEIGHBORS = 20

# Feature engineering
LOWPASS_CUTOFF = 1.2
LOWPASS_ORDER = 5
PCA_COMPONENTS = 3
TEMPORAL_WINDOW_SIZE = int(1000 / 200)  # ~1 second
FREQUENCY_WINDOW_SIZE = int(2800 / 200)  # ~2.8 seconds
KMEANS_CLUSTERS = 5
KMEANS_INIT = 20

# Model training
TEST_SIZE = 0.25
RANDOM_STATE = 42
CV_FOLDS = 5

# Random Forest parameters
RF_N_ESTIMATORS = 100
RF_MIN_SAMPLES_LEAF = 10
RF_CRITERION = "gini"

# Neural Network parameters
NN_HIDDEN_LAYERS = (100,)
NN_MAX_ITER = 2000
NN_ACTIVATION = "logistic"
NN_ALPHA = 0.0001
NN_LEARNING_RATE = "adaptive"

# Visualization
FIGURE_SIZE = (20, 5)
FIGURE_DPI = 100
LINE_WIDTH = 2
PLOT_STYLE = "fivethirtyeight"

# File names
PROCESSED_DATA_FILE = "01_data_processed.pkl"
OUTLIERS_REMOVED_FILE = "02_outliers_removed_chauvenets.pkl"
FEATURES_FILE = "03_data_features.pkl"
MODEL_FILE = "random_forest_model.pkl"

# Logging
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
