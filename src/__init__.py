"""
House Price Prediction Package
"""

__version__ = '1.0.0'
__author__ = 'Big Data Project'

from .preprocessing import DataPreprocessor
from .training import ModelTrainer
from .prediction import Predictor

__all__ = ['DataPreprocessor', 'ModelTrainer', 'Predictor']
