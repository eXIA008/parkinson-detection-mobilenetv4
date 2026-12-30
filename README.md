# MobileNetV4 and Explainable AI for Handwriting Image-Based Parkinson Disease Detection

This is the experiment code for the paper *MobileNetV4 and Explainable AI for Handwriting Image-Based Parkinson Disease Detection*. We trained MobileNetV4-Conv-Medium on the NewHandPD dataset with two-stage transfer learning and compared it with MobileNetV2, MobileNetV3-Large, and EfficientNetV2-S.

**Authors:** Daisaq Hadya Albar and Untari Novia Wisesty (Telkom University, Indonesia)

**Dataset:** [NewHandPD (UNESP)](https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/)

## Notebooks

| Notebook | What it does | Where it appears in the paper |
|---|---|---|
| `parkinson_final.ipynb` | Grid search, final training, evaluation, latency benchmark, Grad-CAM | Hyperparameter table, classification report, confusion matrix, parameter counts and latency |
| `parkinson_final_multiseed.ipynb` | Final training run three times with seed 42, macro metrics, McNemar test, Grad-CAM | Results by drawing type, model comparison table, McNemar p-values |

## Results

The test set has 126 images from 14 subjects. Precision, recall, and F1 are macro averages.

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | AUC | Parameters (M) | Latency (ms) | McNemar p vs MobileNetV4 |
|---|---|---|---|---|---|---|---|---|
| MobileNetV4-Conv-Medium | 96.03 | 96.32 | 96.03 | 96.03 | 0.999 | 8.76 | 21.0 | - |
| MobileNetV2 | 90.48 | 90.64 | 90.48 | 90.47 | 0.967 | 2.55 | 12.8 | 0.0923 |
| MobileNetV3-Large | 96.03 | 96.14 | 96.03 | 96.03 | 0.992 | 4.53 | 14.5 | 1.0000 |
| EfficientNetV2-S | 94.44 | 94.73 | 94.44 | 94.44 | 0.996 | 22.61 | 38.9 | 0.7266 |

None of the three baselines differs significantly from MobileNetV4 in accuracy at α = 0.05. We measured latency on single images with an NVIDIA GeForce GTX 1650 Ti.

MobileNetV4 results by drawing type:

| Drawing | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | AUC |
|---|---|---|---|---|---|
| Spiral | 96.43 | 96.67 | 96.43 | 96.42 | 0.999 |
| Meander | 100.00 | 100.00 | 100.00 | 100.00 | 1.000 |
| Circle | 78.57 | 85.00 | 78.57 | 77.54 | 0.959 |

## Pipeline

```mermaid
flowchart TD
    A[NewHandPD: 594 images, 66 subjects] --> B[Split by subject]
    B --> C[Training set: 468 images, 52 subjects]
    B --> D[Test set: 126 images, 14 subjects]
    C --> E[Separate handwriting, resize to 256x256]
    D --> F[Separate handwriting, resize to 256x256]
    E --> G[MobileNetV4 grid search, 5 folds]
    G --> H[Final training, 4 models]
    E --> H
    H --> I[Evaluation, McNemar test, latency]
    F --> I
    I --> J[Grad-CAM]
```

## Run

Requires Python 3.13 and an NVIDIA GPU with CUDA.

1. Install the packages: `pip install -r requirements.txt`
2. Download the NewHandPD images and zip these folders as `dataset/dataset.zip`: `HealthySpiral`, `HealthyMeander`, `HealthyCircle`, `PatientSpiral`, `PatientMeander`, `PatientCircle`. Both Circle downloads unpack to a folder named `Circle`, so rename each one first.
3. Open either notebook with `jupyter lab` and run all cells.
