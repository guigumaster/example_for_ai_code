"""MNIST Digit Recognizer"""
__version__ = "0.2.0"  # Enhanced version with data augmentation, attribution, HOG+PCA+GS

from . import data
from . import models
from . import utils

__all__ = ['data', 'models', 'utils']