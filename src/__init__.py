# src/__init__.py
"""
Source Package initialization for the Flipkart Gridlock Hackathon 2.0.
Exposes modular steps for data loading, processing, engineering, and model training.
"""

from .utils import setup_logger, verify_submission
from .preprocess import load_and_clean_data
from .features import build_features
from .train import train_and_evaluate

__all__ = [
    'setup_logger',
    'verify_submission',
    'load_and_clean_data',
    'build_features',
    'train_and_evaluate'
]