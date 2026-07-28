"""
Improved outlier removal module with multiple methods and better logging.
"""

import pandas as pd
import numpy as np
import math
import scipy
from sklearn.neighbors import LocalOutlierFactor
from pathlib import Path
from typing import Tuple
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import (
    INTERIM_DATA_DIR, PROCESSED_DATA_FILE, OUTLIERS_REMOVED_FILE,
    PREDICTOR_COLUMNS, OUTLIER_METHOD, CHAUVENET_C, LOF_NEIGHBORS
)
from utils import setup_logger, load_pickle_safe, save_pickle_safe, ProgressTracker


logger = setup_logger(__name__)


def mark_outliers_iqr(dataset: pd.DataFrame, col: str) -> pd.DataFrame:
    """
    Mark values as outliers using the IQR (Interquartile Range) method.
    
    Args:
        dataset: Input DataFrame
        col: Column name to check for outliers
    
    Returns:
        DataFrame with added outlier column
    """
    dataset = dataset.copy()
    Q1 = dataset[col].quantile(0.25)
    Q3 = dataset[col].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    dataset[col + "_outlier"] = (dataset[col] < lower_bound) | (dataset[col] > upper_bound)
    
    return dataset


def mark_outliers_chauvenet(dataset: pd.DataFrame, col: str, C: int = 2) -> pd.DataFrame:
    """
    Mark outliers using Chauvenet's criterion.
    
    Chauvenet's criterion assumes a normal distribution and marks data points
    as outliers if the probability of observing them is below a threshold.
    
    Args:
        dataset: Input DataFrame
        col: Column name to check for outliers
        C: Criterion multiplier (default=2)
    
    Returns:
        DataFrame with added outlier column
    """
    dataset = dataset.copy()
    mean = dataset[col].mean()
    std = dataset[col].std()
    N = len(dataset.index)
    
    if std == 0:
        logger.warning(f"Standard deviation is 0 for {col}, skipping outlier detection")
        dataset[col + "_outlier"] = False
        return dataset
    
    criterion = 1.0 / (C * N)
    deviation = abs(dataset[col] - mean) / std
    
    low = -deviation / math.sqrt(C)
    high = deviation / math.sqrt(C)
    
    prob = []
    mask = []
    
    for i in range(len(dataset.index)):
        prob.append(1.0 - 0.5 * (scipy.special.erf(high.iloc[i]) - scipy.special.erf(low.iloc[i])))
        mask.append(prob[i] < criterion)
    
    dataset[col + "_outlier"] = mask
    
    return dataset


def mark_outliers_lof(dataset: pd.DataFrame, columns: list, n: int = 20) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Mark outliers using Local Outlier Factor (LOF).
    
    LOF is useful for detecting outliers in multi-dimensional data.
    
    Args:
        dataset: Input DataFrame
        columns: List of columns to use for outlier detection
        n: Number of neighbors to use
    
    Returns:
        Tuple of (DataFrame with outlier column, outlier predictions, LOF scores)
    """
    dataset = dataset.copy()
    
    try:
        lof = LocalOutlierFactor(n_neighbors=n)
        data = dataset[columns]
        outliers = lof.fit_predict(data)
        X_scores = lof.negative_outlier_factor_
        
        dataset["outlier_lof"] = outliers == -1
        
        return dataset, outliers, X_scores
        
    except Exception as e:
        logger.error(f"Error in LOF detection: {str(e)}")
        dataset["outlier_lof"] = False
        return dataset, np.array([1] * len(dataset)), np.array([0] * len(dataset))


def remove_outliers_by_method(df: pd.DataFrame, 
                              outlier_columns: list,
                              method: str = "chauvenet") -> pd.DataFrame:
    """
    Remove outliers from specified columns using the chosen method.
    
    Args:
        df: Input DataFrame
        outlier_columns: Columns to check for outliers
        method: Method to use ('iqr', 'chauvenet', 'lof')
    
    Returns:
        DataFrame with outliers replaced by NaN
    """
    logger.info(f"Removing outliers using {method.upper()} method")
    
    outliers_removed_df = df.copy()
    total_outliers = 0
    
    for col in outlier_columns:
        col_outliers = 0
        
        for label in df["label"].unique():
            label_mask = outliers_removed_df["label"] == label
            subset = df[label_mask].copy()
            
            if subset.empty:
                continue
            
            try:
                # Apply outlier detection method
                if method == "iqr":
                    marked_subset = mark_outliers_iqr(subset, col)
                    outlier_col = col + "_outlier"
                elif method == "chauvenet":
                    marked_subset = mark_outliers_chauvenet(subset, col, C=CHAUVENET_C)
                    outlier_col = col + "_outlier"
                elif method == "lof":
                    marked_subset, _, _ = mark_outliers_lof(subset, [col], n=LOF_NEIGHBORS)
                    outlier_col = "outlier_lof"
                else:
                    logger.error(f"Unknown method: {method}")
                    return outliers_removed_df
                
                if outlier_col in marked_subset.columns:
                    # Count outliers
                    n_outliers = marked_subset[outlier_col].sum()
                    col_outliers += n_outliers
                    
                    # Replace outliers with NaN
                    marked_subset.loc[marked_subset[outlier_col], col] = np.nan
                    
                    # Update main dataframe
                    outliers_removed_df.loc[label_mask, col] = marked_subset[col]
                    
                    if n_outliers > 0:
                        logger.debug(f"  {label} - {col}: {n_outliers} outliers removed")
                
            except Exception as e:
                logger.error(f"Error processing {col} for {label}: {str(e)}")
                continue
        
        total_outliers += col_outliers
        logger.info(f"{col}: {col_outliers} total outliers removed")
    
    logger.info(f"Total outliers removed: {total_outliers}")
    
    # Log missing value summary
    missing_summary = outliers_removed_df[outlier_columns].isna().sum()
    logger.info(f"\nMissing values after outlier removal:\n{missing_summary}")
    
    return outliers_removed_df


def main():
    """Main execution function."""
    try:
        logger.info("=" * 60)
        logger.info("Starting outlier removal pipeline")
        logger.info("=" * 60)
        
        # Load processed data
        input_file = INTERIM_DATA_DIR / PROCESSED_DATA_FILE
        df = load_pickle_safe(input_file, logger)
        
        if df is None:
            logger.error("Failed to load input data")
            return
        
        logger.info(f"Loaded data shape: {df.shape}")
        logger.info(f"Processing columns: {PREDICTOR_COLUMNS}")
        
        # Remove outliers
        outliers_removed_df = remove_outliers_by_method(
            df, 
            PREDICTOR_COLUMNS, 
            method=OUTLIER_METHOD
        )
        
        # Save cleaned data
        output_file = INTERIM_DATA_DIR / OUTLIERS_REMOVED_FILE
        
        if save_pickle_safe(outliers_removed_df, output_file, logger):
            logger.info("=" * 60)
            logger.info("Outlier removal completed successfully!")
            logger.info(f"Output file: {output_file}")
            logger.info(f"Final dataset shape: {outliers_removed_df.shape}")
            logger.info("=" * 60)
        else:
            logger.error("Failed to save cleaned data")
            
    except Exception as e:
        logger.error(f"Pipeline failed with error: {str(e)}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
