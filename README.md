# Binary Action Recognition with UCF101 (PyTorch)

This project implements a video action recognition system using a subset of the UCF101 dataset and PyTorch. The model classifies videos into one of several action classes by sampling frames, extracting features with a 2D CNN, and aggregating temporal information.

## Features

- Uses a 5-class subset of UCF101 (e.g., Basketball, BasketballDunk, Typing, PlayingGuitar, Drumming)
- Uniform frame sampling for robust action coverage
- Preprocessing: resizing, normalization, and tensor conversion
- Custom PyTorch `Dataset` and `DataLoader` for efficient video loading
- CNN-based model with temporal mean pooling for video-level classification
- Training, validation, and test loops with accuracy and F1-score reporting
- Visualization: training curves, confusion matrix, and per-class metrics

## Usage

1. Place the UCF101 subset and CSV splits in the specified `data_dir`.
2. Run the notebook to train and evaluate the model.
3. Review the provided code and fill in any TODOs as needed.

## Requirements

- Python 3.x
- PyTorch
- OpenCV
- pandas, numpy, matplotlib, seaborn, scikit-learn, tqdm



This notebook is ideal for learning video classification pipelines and experimenting with action recognition models on small datasets. And this was our final exam in CI-LAB Fall 2025 @IUT.ac .
