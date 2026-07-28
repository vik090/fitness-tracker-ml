"""
Improved data processing module with logging, error handling, and type hints.
Processes raw MetaMotion sensor data into a unified dataset.
"""

import pandas as pd
from glob import glob
from pathlib import Path
from typing import Tuple, List
import sys

# Add src directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import (
    RAW_DATA_DIR, INTERIM_DATA_DIR, RESAMPLING_RULE,
    PROCESSED_DATA_FILE, ACCELEROMETER_COLUMNS, GYROSCOPE_COLUMNS
)
from utils import setup_logger, ensure_dir, save_pickle_safe, ProgressTracker


logger = setup_logger(__name__)


def read_data_from_files(files: List[Path]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Read and parse accelerometer and gyroscope data from CSV files.
    
    Args:
        files: List of file paths to process
    
    Returns:
        Tuple of (accelerometer_df, gyroscope_df)
    """
    acc_df = pd.DataFrame()
    gyr_df = pd.DataFrame()
    
    acc_set = 1
    gyr_set = 1
    
    progress = ProgressTracker(len(files), logger)
    
    for f in files:
        try:
            f_path = Path(f)
            parts = f_path.name.split("-")
            
            if len(parts) < 3:
                logger.warning(f"Skipping file with unexpected name format: {f_path.name}")
                continue
            
            participant = parts[0]
            label = parts[1]
            category = parts[2].rstrip("123").rstrip("_MetaWear_2019")
            
            df = pd.read_csv(f)
            
            df["participant"] = participant
            df["label"] = label
            df["category"] = category
            
            if "Accelerometer" in f_path.name:
                df["set"] = acc_set
                acc_set += 1
                acc_df = pd.concat([acc_df, df], ignore_index=False)
            
            elif "Gyroscope" in f_path.name:
                df["set"] = gyr_set
                gyr_set += 1
                gyr_df = pd.concat([gyr_df, df], ignore_index=False)
            
            progress.update(f"Processed {f_path.name}")
            
        except Exception as e:
            logger.error(f"Error processing file {f}: {str(e)}")
            continue
    
    # Convert timestamps to datetime index
    try:
        acc_df.index = pd.to_datetime(acc_df["epoch (ms)"], unit="ms")
        gyr_df.index = pd.to_datetime(gyr_df["epoch (ms)"], unit="ms")
        
        # Remove unnecessary columns
        for col in ["epoch (ms)", "time (01:00)", "elapsed (s)"]:
            if col in acc_df.columns:
                del acc_df[col]
            if col in gyr_df.columns:
                del gyr_df[col]
        
        logger.info(f"Accelerometer data shape: {acc_df.shape}")
        logger.info(f"Gyroscope data shape: {gyr_df.shape}")
        
    except Exception as e:
        logger.error(f"Error converting timestamps: {str(e)}")
        raise
    
    return acc_df, gyr_df


def merge_datasets(acc_df: pd.DataFrame, gyr_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge accelerometer and gyroscope datasets.
    
    Args:
        acc_df: Accelerometer DataFrame
        gyr_df: Gyroscope DataFrame
    
    Returns:
        Merged DataFrame with standardized column names
    """
    try:
        logger.info("Merging accelerometer and gyroscope data...")
        
        # Take only the measurement columns from accelerometer
        data_merged = pd.concat([acc_df.iloc[:, :3], gyr_df], axis=1)
        
        # Standardize column names
        data_merged.columns = [
            "acc_x", "acc_y", "acc_z",
            "gyr_x", "gyr_y", "gyr_z",
            "participant", "label", "category", "set"
        ]
        
        logger.info(f"Merged data shape: {data_merged.shape}")
        logger.info(f"Unique labels: {data_merged['label'].unique()}")
        logger.info(f"Unique participants: {data_merged['participant'].unique()}")
        
        return data_merged
        
    except Exception as e:
        logger.error(f"Error merging datasets: {str(e)}")
        raise


def resample_data(data_merged: pd.DataFrame, sampling_rule: str = RESAMPLING_RULE) -> pd.DataFrame:
    """
    Resample data to a consistent frequency using daily grouping.
    
    Args:
        data_merged: Merged sensor data
        sampling_rule: Resampling frequency rule (e.g., '200ms')
    
    Returns:
        Resampled DataFrame
    """
    try:
        logger.info(f"Resampling data to {sampling_rule}...")
        
        sampling = {
            "acc_x": "mean",
            "acc_y": "mean",
            "acc_z": "mean",
            "gyr_x": "mean",
            "gyr_y": "mean",
            "gyr_z": "mean",
            "participant": "last",
            "label": "last",
            "category": "last",
            "set": "last",
        }
        
        # Group by day to handle data across multiple days
        days = [g for n, g in data_merged.groupby(pd.Grouper(freq="D"))]
        logger.info(f"Processing {len(days)} day(s) of data...")
        
        # Resample each day and combine
        resampled_days = []
        for i, day_df in enumerate(days, 1):
            if not day_df.empty:
                resampled = day_df.resample(rule=sampling_rule).apply(sampling).dropna()
                resampled_days.append(resampled)
                logger.debug(f"Day {i}: {len(day_df)} -> {len(resampled)} samples")
        
        data_resampled = pd.concat(resampled_days)
        data_resampled["set"] = data_resampled["set"].astype("int")
        
        logger.info(f"Resampled data shape: {data_resampled.shape}")
        logger.info(f"Total sets: {data_resampled['set'].nunique()}")
        
        return data_resampled
        
    except Exception as e:
        logger.error(f"Error resampling data: {str(e)}")
        raise


def main():
    """Main execution function."""
    try:
        logger.info("=" * 60)
        logger.info("Starting data processing pipeline")
        logger.info("=" * 60)
        
        # Ensure output directory exists
        ensure_dir(INTERIM_DATA_DIR)
        
        # Find all CSV files
        files = list(RAW_DATA_DIR.glob("*.csv"))
        
        if not files:
            logger.error(f"No CSV files found in {RAW_DATA_DIR}")
            logger.error("Please ensure raw data is placed in the correct directory")
            return
        
        logger.info(f"Found {len(files)} CSV files to process")
        
        # Read and parse files
        acc_df, gyr_df = read_data_from_files(files)
        
        if acc_df.empty or gyr_df.empty:
            logger.error("No data was successfully loaded")
            return
        
        # Merge datasets
        data_merged = merge_datasets(acc_df, gyr_df)
        
        # Resample to consistent frequency
        data_resampled = resample_data(data_merged)
        
        # Save processed data
        output_file = INTERIM_DATA_DIR / PROCESSED_DATA_FILE
        
        if save_pickle_safe(data_resampled, output_file, logger):
            logger.info("=" * 60)
            logger.info("Data processing completed successfully!")
            logger.info(f"Output file: {output_file}")
            logger.info(f"Final dataset shape: {data_resampled.shape}")
            logger.info("=" * 60)
        else:
            logger.error("Failed to save processed data")
            
    except Exception as e:
        logger.error(f"Pipeline failed with error: {str(e)}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
