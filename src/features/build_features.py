import pandas as pd
import numpy as np
from pathlib import Path
import sys
from typing import List

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import (
    LOWPASS_CUTOFF, LOWPASS_ORDER, PCA_COMPONENTS,
    TEMPORAL_WINDOW_SIZE, FREQUENCY_WINDOW_SIZE,
    KMEANS_CLUSTERS, KMEANS_INIT, INTERIM_DATA_DIR,
    FEATURES_FILE, OUTLIERS_REMOVED_FILE
)
from utils import setup_logger

sys.path.append(str(Path(__file__).resolve().parent))
from DataTransformation import LowPassFilter, PrincipalComponentAnalysis
from TemporalAbstraction import NumericalAbstraction
from FrequencyAbstraction import FourierTransformation
from sklearn.cluster import KMeans

logger = setup_logger(__name__)


def main() -> None:
    input_file = INTERIM_DATA_DIR / OUTLIERS_REMOVED_FILE
    output_file = INTERIM_DATA_DIR / FEATURES_FILE

    if not input_file.exists():
        logger.error(f"Input file not found: {input_file}")
        return

    logger.info("Loading data...")
    df = pd.read_pickle(input_file)
    predictor_columns: List[str] = list(df.columns[:6])

    logger.info("Handling missing values...")
    for col in predictor_columns:
        df[col] = df[col].interpolate()

    logger.info("Calculating durations...")
    for s in df["set"].unique():
        start = df[df["set"] == s].index[0]
        stop = df[df["set"] == s].index[-1]
        duration = stop - start
        df.loc[(df["set"] == s), "duration"] = duration.seconds

    logger.info("Applying LowPass filter...")
    df_lowpass = df.copy()
    low_pass = LowPassFilter()
    for col in predictor_columns:
        df_lowpass = low_pass.low_pass_filter(df_lowpass, col, 1000 / 200, LOWPASS_CUTOFF, order=LOWPASS_ORDER)
        df_lowpass[col] = df_lowpass[col + "_lowpass"]
        del df_lowpass[col + "_lowpass"]

    logger.info("Applying PCA...")
    df_pca = df_lowpass.copy()
    pca = PrincipalComponentAnalysis()
    df_pca = pca.apply_pca(df_pca, predictor_columns, PCA_COMPONENTS)

    logger.info("Calculating sum of squares...")
    df_squared = df_pca.copy()
    acc_r = df_squared["acc_x"] ** 2 + df_squared["acc_y"] ** 2 + df_squared["acc_z"] ** 2
    gyr_r = df_squared["gyr_x"] ** 2 + df_squared["gyr_y"] ** 2 + df_squared["gyr_z"] ** 2
    df_squared["acc_r"] = np.sqrt(acc_r)
    df_squared["gyr_r"] = np.sqrt(gyr_r)

    logger.info("Applying Temporal Abstraction...")
    df_temporal = df_squared.copy()
    num_abs = NumericalAbstraction()
    predictor_columns = predictor_columns + ["acc_r", "gyr_r"]
    ws = TEMPORAL_WINDOW_SIZE
    df_temporal_list = []
    for s in df_temporal["set"].unique():
        subset = df_temporal[df_temporal["set"] == s].copy()
        for col in predictor_columns:
            subset = num_abs.abstract_numerical(subset, [col], ws, "mean")
            subset = num_abs.abstract_numerical(subset, [col], ws, "std")
        df_temporal_list.append(subset)
    df_temporal = pd.concat(df_temporal_list)

    logger.info("Applying Frequency Abstraction...")
    df_freq = df_temporal.copy().reset_index()
    freq_abs = FourierTransformation()
    ws = FREQUENCY_WINDOW_SIZE
    df_freq_list = []
    for s in df_freq["set"].unique():
        subset = df_freq[df_freq["set"] == s].reset_index(drop=True).copy()
        subset = freq_abs.abstract_frequency(subset, predictor_columns, ws, int(1000 / 200))
        df_freq_list.append(subset)
    df_freq = pd.concat(df_freq_list).set_index("epoch (ms)", drop=True)

    df_freq = df_freq.dropna()
    df_freq = df_freq.iloc[::2]

    logger.info("Applying Clustering...")
    df_cluster = df_freq.copy()
    cluster_columns = ["acc_x", "acc_y", "acc_z"]
    kmeans = KMeans(n_clusters=KMEANS_CLUSTERS, n_init=KMEANS_INIT, random_state=0)
    subset = df_cluster[cluster_columns]
    df_cluster["cluster"] = kmeans.fit_predict(subset)

    logger.info(f"Saving features to {output_file}...")
    df_cluster.to_pickle(output_file)
    logger.info("Done.")


if __name__ == "__main__":
    main()
