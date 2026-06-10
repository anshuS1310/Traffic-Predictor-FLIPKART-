# src/utils.py
import logging
import os
import pandas as pd
import numpy as np

def setup_logger():
    """
    Setup logging configuration for tracking the pipeline progress.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.StreamHandler()
        ]
    )
    return logging.getLogger("GridlockHackathon")

def verify_submission(submission_df, sample_sub_path):
    """
    Validate predictions file format and contents.
    Dynamically counts rows from the actual dataset to avoid hardcoded mismatches.
    """
    logger = setup_logger()
    
    # Load sample submission template to compare structure
    sample_sub = pd.read_csv(sample_sub_path)
    
    # Dynamically determine the true expected row count by checking test.csv shape
    test_csv_path = os.path.join(os.path.dirname(sample_sub_path), 'test.csv')
    if os.path.exists(test_csv_path):
        expected_rows = len(pd.read_csv(test_csv_path, usecols=['Index']))
        logger.info(f"Expected submission rows (from test.csv): {expected_rows}")
    else:
        expected_rows = 41778
        logger.warning(f"test.csv not found adjacent to sample submission. Using fallback expected rows: {expected_rows}")
    
    # Rule 1: Check dimensions matches the target test set
    if len(submission_df) != expected_rows:
        raise ValueError(f"Row count mismatch! Expected {expected_rows} rows, got {len(submission_df)}.")
        
    # Rule 2: Check columns match expected output format
    expected_cols = list(sample_sub.columns)
    if list(submission_df.columns) != expected_cols:
        raise ValueError(f"Column mismatch! Expected columns {expected_cols}, got {list(submission_df.columns)}.")
        
    # Rule 3: Check for NaN values in predictions
    if submission_df['demand'].isnull().any():
        raise ValueError("The submission contains NaN/missing values in the 'demand' column.")
        
    # Rule 4: Check if demand is bounded between [0.0, 1.0]
    if (submission_df['demand'] < 0.0).any() or (submission_df['demand'] > 1.0).any():
        raise ValueError("Predicted demand values fall outside the valid [0.0, 1.0] scale boundary.")
        
    logger.info("✓ All submission structural checks passed successfully!")
    return True