"""
Utility functions for the Fitness Tracker project.
Provides common functionality used across multiple modules.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
import pandas as pd


def setup_logger(name: str, log_level: str = "INFO") -> logging.Logger:
    """
    Set up a logger with consistent formatting.
    
    Args:
        name: Name of the logger (usually __name__)
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Only add handler if none exist (avoid duplicate logs)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(getattr(logging, log_level.upper()))
        
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger


def ensure_dir(directory: Path) -> None:
    """
    Create directory if it doesn't exist.
    
    Args:
        directory: Path to directory
    """
    directory.mkdir(parents=True, exist_ok=True)


def load_pickle_safe(file_path: Path, 
                     logger: Optional[logging.Logger] = None) -> Optional[pd.DataFrame]:
    """
    Safely load a pickle file with error handling.
    
    Args:
        file_path: Path to pickle file
        logger: Optional logger for messages
    
    Returns:
        DataFrame if successful, None otherwise
    """
    try:
        if not file_path.exists():
            if logger:
                logger.error(f"File not found: {file_path}")
            return None
        
        df = pd.read_pickle(file_path)
        
        if logger:
            logger.info(f"Successfully loaded {file_path.name} - Shape: {df.shape}")
        
        return df
    
    except Exception as e:
        if logger:
            logger.error(f"Error loading {file_path}: {str(e)}")
        return None


def save_pickle_safe(df: pd.DataFrame, 
                     file_path: Path,
                     logger: Optional[logging.Logger] = None) -> bool:
    """
    Safely save a DataFrame to pickle with error handling.
    
    Args:
        df: DataFrame to save
        file_path: Path where to save the file
        logger: Optional logger for messages
    
    Returns:
        True if successful, False otherwise
    """
    try:
        # Ensure directory exists
        ensure_dir(file_path.parent)
        
        # Save the file
        df.to_pickle(file_path)
        
        if logger:
            logger.info(f"Successfully saved to {file_path}")
        
        return True
    
    except Exception as e:
        if logger:
            logger.error(f"Error saving to {file_path}: {str(e)}")
        return False


class ProgressTracker:
    """Simple progress tracker for iterative operations."""
    
    def __init__(self, total: int, logger: Optional[logging.Logger] = None):
        self.total = total
        self.current = 0
        self.logger = logger
    
    def update(self, message: str = ""):
        """Update progress."""
        self.current += 1
        pct = (self.current / self.total) * 100
        
        if self.logger:
            self.logger.info(f"Progress: {self.current}/{self.total} ({pct:.1f}%) {message}")
    
    def reset(self):
        """Reset counter."""
        self.current = 0
