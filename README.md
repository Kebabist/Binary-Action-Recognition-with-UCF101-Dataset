# Binary Action Recognition with UCF101 (PyTorch)

A video action recognition project built with PyTorch, using a five-class subset of the UCF101 dataset. The pipeline samples video frames, extracts spatial features with a 2D convolutional neural network, and aggregates frame-level predictions into video-level classifications.

## Overview

The project explores a practical video classification pipeline, from loading and preprocessing raw videos to training and evaluating a deep learning model.

Rather than processing entire videos at once, the system samples a fixed number of frames from each video. A 2D CNN extracts features from individual frames, and temporal mean pooling aggregates these features to produce a video-level prediction.

## Dataset

The experiments use a five-class subset of [UCF101](https://www.crcv.ucf.edu/data/UCF101.php), a benchmark dataset containing videos of human actions.

The selected classes are:

- Basketball
- BasketballDunk
- Typing
- PlayingGuitar
- Drumming

The dataset is organized into training, validation, and test splits, with CSV files defining the video samples assigned to each split.

## Method

The classification pipeline consists of the following stages:

1. **Video loading:** Read video files using OpenCV.
2. **Frame sampling:** Uniformly sample a fixed number of frames from each video.
3. **Preprocessing:** Resize frames, normalize pixel values, and convert them into PyTorch tensors.
4. **Feature extraction:** Use a 2D CNN to extract spatial representations from sampled frames.
5. **Temporal aggregation:** Apply mean pooling across frame-level features to obtain a video-level representation.
6. **Classification:** Predict one of the five action categories.

## Implementation

The project includes:

- Custom PyTorch `Dataset` and `DataLoader` implementations for video loading and batching.
- Frame sampling and preprocessing utilities.
- A CNN-based video classification model.
- Training, validation, and test pipelines.
- Accuracy and F1-score evaluation.
- Training and validation loss/metric curves.
- Confusion matrix and per-class performance visualizations.

## Results

The model achieved the following performance on the held-out test split:

| Metric | Score |
|---|---:|
| Test accuracy | 56.0% |
| Macro F1-score | 0.56 |

These results provide a baseline for evaluating the effectiveness of the implemented frame-based video classification pipeline on the selected five-class subset.

## Installation

Clone the repository:

```bash
git clone https://github.com/Kebabist/Binary-Action-Recognition-with-UCF101-Dataset.git
cd Binary-Action-Recognition-with-UCF101-Dataset
```

Install the required dependencies:

```bash
pip install torch torchvision opencv-python pandas numpy matplotlib seaborn scikit-learn tqdm
```

For GPU acceleration, install the PyTorch version compatible with your CUDA environment. See the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Data Setup

1. Download the UCF101 dataset from the [official dataset page](https://www.crcv.ucf.edu/data/UCF101.php).
2. Select and organize the five action categories used in the project.
3. Place the video files in the expected dataset directory.
4. Configure the dataset path (`data_dir`) in the notebook.
5. Ensure the CSV split files point to the correct video paths and labels.

The expected directory structure depends on the paths configured in the notebook.

## Running the Project

Open the notebook and execute its cells in order:

1. Configure the dataset and experiment paths.
2. Load the training, validation, and test splits.
3. Initialize the datasets, data loaders, and model.
4. Train the model and monitor validation performance.
5. Evaluate the selected model on the test split.
6. Inspect the generated training curves, confusion matrix, and per-class metrics.

## Evaluation

The project reports:

- **Accuracy:** Overall proportion of correctly classified videos.
- **Macro F1-score:** Unweighted average of the F1-scores across the five classes, giving each class equal importance.

The confusion matrix and per-class metrics provide additional insight into class-specific performance and potential classification errors.

## Limitations

- The experiments use only five classes rather than the complete UCF101 dataset.
- Temporal information is aggregated through mean pooling rather than an explicit temporal sequence model.
- Performance depends on frame sampling, dataset size, and the selected train/validation/test splits.
- The reported results should be interpreted within the scope of this subset and experimental setup.

## Technologies

- Python
- PyTorch
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Repository

Source code and notebook: [Kebabist/Binary-Action-Recognition-with-UCF101-Dataset](https://github.com/Kebabist/Binary-Action-Recognition-with-UCF101-Dataset)
