# src/preprocess.py
import pandas as pd
import numpy as np
import os
from src.utils import setup_logger

logger = setup_logger()

def load_and_clean_data(train_path, test_path):
    """
    Load datasets, handle missing values, and clean categorical/binary strings.
    """
    logger.info("Loading raw datasets...")
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError("Missing train.csv or test.csv file.")
        
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    
    # Separate target variable and indices
    y_train = train['demand'].values
    train_idx = train['Index']
    test_idx = test['Index']
    
    # Drop target from training features before concatenating
    train_features = train.drop(columns=['demand'])
    
    # Combine datasets to process categories consistently
    combined = pd.concat([train_features, test], axis=0).reset_index(drop=True)
    logger.info(f"Combined data shape for preprocessing: {combined.shape}")
    
    # Convert binary flags to integer 0/1
    logger.info("Encoding binary flags for LargeVehicles and Landmarks...")
    combined['LargeVehicles'] = combined['LargeVehicles'].map({'Allowed': 1, 'Not Allowed': 0}).fillna(0).astype(int)
    combined['Landmarks'] = combined['Landmarks'].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)
    
    # Impute missing values for categorical columns
    logger.info("Imputing missing categories for RoadType and Weather...")
    combined['RoadType'] = combined['RoadType'].fillna('Unknown').astype(str)
    combined['Weather'] = combined['Weather'].fillna('Unknown').astype(str)
    
    # Impute Temperature using median of the training set (prevents leakage)
    train_median_temp = train['Temperature'].median()
    logger.info(f"Imputing missing Temperature using train median: {train_median_temp:.4f}")
    combined['Temperature'] = combined['Temperature'].fillna(train_median_temp)
    
    # Split back into clean training and testing sets
    X_train_clean = combined.iloc[:len(train)].copy()
    X_test_clean = combined.iloc[len(train):].copy()
    
    # Restore original index values
    X_train_clean['Index'] = train_idx.values
    X_test_clean['Index'] = test_idx.values
    
    logger.info("Data preprocessing completed.")
    return X_train_clean, y_train, X_test_clean