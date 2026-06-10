# src/features.py
import pandas as pd
import numpy as np
from src.utils import setup_logger

logger = setup_logger()

def build_features(X_train, y_train, X_test):
    """
    Extract time components and regional prefix boundaries from timestamps and geohashes.
    """
    logger.info("Extracting time and regional features...")
    
    X_tr = X_train.copy()
    X_te = X_test.copy()
    
    # Process both datasets to create time-based and geohash-prefix columns
    for df in [X_tr, X_te]:
        # Parse timestamp string to absolute minutes from midnight
        df['abs_min'] = df['timestamp'].str.split(':', expand=True).astype(int).apply(lambda r: r[0]*60 + r[1], axis=1)
        df['hour'] = df['abs_min'] // 60
        
        # Extract 4-char and 5-char prefixes from the geohash string
        df['region4'] = df['geohash'].str[:4]
        df['region5'] = df['geohash'].str[:5]
        
        # Generate cyclical sine/cosine time representations
        df['sin_time'] = np.sin(2 * np.pi * df['abs_min'] / 1440.0)
        df['cos_time'] = np.cos(2 * np.pi * df['abs_min'] / 1440.0)
        
        # Traffic indicator flags
        df['is_rush_hour'] = df['hour'].isin([8, 9, 10, 17, 18, 19, 20]).astype(int)
        df['is_late_night'] = df['hour'].isin([0, 1, 2, 3, 4, 5]).astype(int)
        
    # Combine datasets to ensure categorical levels align correctly
    combined = pd.concat([X_tr, X_te], axis=0).reset_index(drop=True)
    
    # Convert string columns to categorical type
    categorical_cols = ['geohash', 'region4', 'region5', 'RoadType', 'Weather']
    for col in categorical_cols:
        combined[col] = combined[col].astype(str)
        combined[col] = combined[col].astype('category')
        
    X_train_out = combined.iloc[:len(X_tr)].copy()
    X_test_out = combined.iloc[len(X_tr):].copy()
    
    logger.info("Time and regional features extracted successfully.")
    return X_train_out, X_test_out