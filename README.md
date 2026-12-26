# ROCKET Time-Series Classification on ECG5000

An experimental time-series classification project based on the original **ROCKET** implementation by Angus Dempster, François Petitjean, and Geoff Webb.

Original repository: https://github.com/angus924/rocket

This project evaluates ROCKET on the ECG5000 dataset using three different numbers of random convolutional kernels: 1,000, 5,000, and 10,000.

## 1. Project Overview

ROCKET (RandOm Convolutional KErnel Transform) is a time-series classification method that transforms time-series data using random convolutional kernels and then applies a linear classifier.

The goal of this project is to:
- Apply ROCKET to ECG5000.
- Evaluate classification performance.
- Compare different numbers of random kernels.
- Analyze accuracy, F1 scores, and execution time.

## 2. Dataset

**Dataset:** ECG5000

- Training samples: 500
- Testing samples: 4,500
- Time points per sample: 140
- Number of classes: 5 (labels 1–5)

The dataset uses UCR text format. The first value in each row represents the class label, and the remaining 140 values represent the time series.

Dataset files are expected under:

```text
Data/
└── ECG5000/
    ├── ECG5000_TRAIN.txt
    └── ECG5000_TEST.txt
```

Dataset source and redistribution details should be documented before redistributing the dataset files.

## 3. Technologies Used

- Python
- NumPy
- Numba
- Pandas
- Scikit-learn
- Matplotlib

## 4. Installation

Run these commands from the project root in Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install numpy numba pandas scikit-learn matplotlib
```

## 5. Run Experiments

Run the following commands to reproduce the experiments:

**1,000 kernels**

```powershell
python code/run_ecg5000_rocket.py --kernels 1000 --seed 42 --output results_ecg5000
```

**5,000 kernels**

```powershell
python code/run_ecg5000_rocket.py --kernels 5000 --seed 42 --output results_ecg5000_5000
```

**10,000 kernels**

```powershell
python code/run_ecg5000_rocket.py --kernels 10000 --seed 42 --output results_ecg5000_10000
```

## 6. Experiment Results

The following results were obtained from the three experiments.

| Kernels | Accuracy | Macro F1 | Weighted F1 | Total Time |
|---:|---:|---:|---:|---:|
| 1,000 | 94.71% | 0.6048 | 0.9396 | 1.02 s |
| 5,000 | 94.60% | 0.6006 | 0.9381 | 3.71 s |
| 10,000 | 94.73% | 0.6108 | 0.9408 | 6.89 s |

### Observations

- The 10,000-kernel experiment achieved the highest accuracy and macro F1 in these runs.
- The 1,000-kernel experiment was the fastest.
- Increasing the number of kernels increased execution time.
- The difference in overall accuracy between the experiments was small.
- Minority classes were more difficult to classify because the dataset is imbalanced.

These results represent the recorded runs with random seed 42; they are not a guarantee of identical timings on other machines.

## 7. Evaluation Metrics

The experiments report:

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Weighted F1-score
- Training time
- Testing time
- Total execution time

Macro F1 is particularly important because the ECG5000 dataset has an imbalanced class distribution. Accuracy alone does not fully describe performance on rare classes.

## 8. Generated Output Files

Each experiment produces a results directory containing:

- `metrics_summary.csv` – overall evaluation metrics and execution times.
- `classification_report.csv` – precision, recall, F1-score, and support for each class.
- `confusion_matrix.csv` – actual versus predicted classes.
- `predictions.csv` – actual and predicted test labels.
- `run_info.json` – experiment configuration and metrics.

The comparison script:

```powershell
python code/compare_ecg5000_experiments.py
```

generates a comparison CSV and graphs in `analysis_ecg5000/`.

## 9. Methodology Note

The original ROCKET implementation is retained for generating random convolutional kernels and transforming the time-series data.

For classification, this experiment uses a Scikit-learn pipeline with `StandardScaler` and `RidgeClassifierCV`.

This is a modernized preprocessing approach rather than an exact reproduction of every setting in the original UCR experiment scripts. Scaling is fitted on training features only.

The ROCKET transform produces two features per random kernel:
- Proportion of positive convolution outputs (PPV).
- Maximum convolution response.

## 10. Original Research Paper

Dempster, A., Petitjean, F., and Webb, G. (2020).

"ROCKET: Exceptionally Fast and Accurate Time Series Classification Using Random Convolutional Kernels."

*Data Mining and Knowledge Discovery*, 34, 1454–1495.

https://doi.org/10.1007/s10618-020-00701-z

## 11. Acknowledgements

This project builds upon the original ROCKET research and open-source implementation by Angus Dempster, François Petitjean, and Geoff Webb.

Original implementation: https://github.com/angus924/rocket
