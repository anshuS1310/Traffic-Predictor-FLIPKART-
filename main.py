# main.py
import os
import pandas as pd
import numpy as np
from src.utils import setup_logger, verify_submission
from src.preprocess import load_and_clean_data
from src.features import build_features
from src.train import train_and_evaluate

def main():
    # Initialize pipeline logging
    logger = setup_logger()
    logger.info("=========================================================")
    logger.info("STARTING FLIPKART GRIDLOCK HACKATHON 2.0 ML PIPELINE")
    logger.info("=========================================================")
    
    # Path configurations
    TRAIN_PATH = os.path.join('dataset', 'train.csv')
    TEST_PATH = os.path.join('dataset', 'test.csv')
    SAMPLE_SUB_PATH = os.path.join('dataset', 'sample_submission.csv')
    
    OUTPUT_DIR = 'outputs'
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    FINAL_SUBMISSION_PATH = os.path.join(OUTPUT_DIR, 'submission.csv')
    
    # Step 1: Preprocessing & Data Cleaning
    logger.info("[Step 1/4]: Loading and cleaning raw datasets...")
    X_train_raw, y_train, X_test_raw = load_and_clean_data(TRAIN_PATH, TEST_PATH)
    
    # Save the test index column for formatting the final submission
    test_submission_indices = X_test_raw['Index'].values
    
    # Step 2: Feature Engineering
    logger.info("[Step 2/4]: Extracting time components and spatial categories...")
    X_train, X_test = build_features(X_train_raw, y_train, X_test_raw)
    
    # Step 3: Model Training & Evaluation
    logger.info("[Step 3/4]: Training seed-averaged LightGBM models with 5-Fold CV...")
    test_predictions = train_and_evaluate(X_train, y_train, X_test)
    
    # Step 4: Validate and Save Submission File
    logger.info("[Step 4/4]: Formatting and validating the submission...")
    
    # Clip predictions to [0, 1] as demand cannot go outside these boundaries
    test_predictions = np.clip(test_predictions, 0.0, 1.0)
    
    # Create final submission DataFrame
    submission_df = pd.DataFrame({
        'Index': test_submission_indices,
        'demand': test_predictions
    })
    
    # Run structural validation checks
    try:
        verify_submission(submission_df, SAMPLE_SUB_PATH)
        
        # Save submission file
        submission_df.to_csv(FINAL_SUBMISSION_PATH, index=False)
        logger.info(f"✓ Submission successfully saved to: '{FINAL_SUBMISSION_PATH}'")
        logger.info("=========================================================")
        logger.info("PIPELINE RUN COMPLETED SUCCESSFULLY!")
        logger.info("=========================================================")
        
    except Exception as e:
        logger.error(f"❌ Submission validation failed: {str(e)}")

if __name__ == '__main__':
    main()