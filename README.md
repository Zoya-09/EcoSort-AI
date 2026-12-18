
# ♻️ EcoSort AI

### Intelligent Waste Classification and Automated Sorting Using Deep Learning

EcoSort AI is an end-to-end applied machine learning project designed to classify waste materials into nine categories using deep learning. The system combines comparative model experimentation, data quality assessment, transfer learning, fine-tuning, and confidence-based decision-making to support intelligent waste segregation.

The project includes an interactive Streamlit application that enables image-based waste classification, prediction confidence visualization, simulated sorting decisions, and model performance analysis.

## Key Features

- Classification of nine waste material categories.
- Automated image quality assessment and duplicate detection.
- Comparative analysis of ResNet18 and MobileNetV3-Small.
- Transfer learning and partial model fine-tuning.
- Class imbalance handling using weighted cross-entropy loss.
- Confidence-based classification and manual review flagging.
- Single and multiple image upload support.
- Downloadable prediction reports in CSV format.
- Interactive model performance dashboard.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Models | ResNet18, MobileNetV3-Small |
| Data Processing | Pandas, NumPy |
| Image Processing | Pillow |
| Model Evaluation | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Training Environment | Google Colab, NVIDIA Tesla T4 |

## Dataset

The project uses the **Merged Waste Classification Dataset (MWCD), 2026**, which integrates four publicly available waste image datasets into a standardized classification dataset.

**Dataset Source:**  
https://data.mendeley.com/datasets/x863v66fv3/1

**DOI:** 10.17632/x863v66fv3.1

### Dataset Statistics

| Description | Number of Images |
|---|---:|
| Original Dataset | 35,168 |
| Redundant Exact Duplicate Copies | 2,492 |
| Conflicting Label Groups | 3 |
| Corrupted Images | 0 |
| Total Excluded Records | 2,495 |
| Cleaned Dataset | 32,673 |
| Training Set | 22,871 |
| Validation Set | 4,901 |
| Test Set | 4,901 |

### Classification Categories

| Category | Original Images | Cleaned Images |
|---|---:|---:|
| Battery | 1,727 | 1,701 |
| Cardboard | 3,166 | 2,763 |
| Glass | 4,678 | 4,177 |
| Metal | 2,911 | 2,488 |
| Organic | 2,547 | 2,531 |
| Paper | 3,496 | 2,886 |
| Plastic | 3,897 | 3,385 |
| Textile | 10,964 | 10,960 |
| Trash | 1,782 | 1,782 |
| **Total** | **35,168** | **32,673** |

## Project Architecture

```mermaid
flowchart TD
    A[Waste Image Dataset] --> B[Exploratory Data Analysis]
    B --> C[Data Quality Assessment]
    C --> D[Duplicate and Conflicting Label Removal]
    D --> E[Stratified Dataset Splitting]
    E --> F[Image Preprocessing and Augmentation]
    F --> G[ResNet18]
    F --> H[MobileNetV3-Small]
    G --> I[Comparative Model Evaluation]
    H --> I
    I --> J[Partial Fine-Tuning]
    J --> K[Final Test Evaluation]
    K --> L[Confidence-Based Decision System]
    L --> M[Streamlit Application]
```

## Live Demo

[Launch EcoSort AI](https://ecosort-ai-2.streamlit.app/)


## Methodology

### 1. Data Quality Assessment

A comprehensive data quality audit was conducted across all 35,168 images to identify:

- Corrupted and unreadable images.
- Exact duplicate files using SHA-256 hashing.
- Identical images assigned conflicting class labels.
- Inconsistent image resolutions and colour modes.
- Class distribution imbalance.

Following data cleaning, 32,673 images were retained for model development.

### 2. Data Preprocessing

Images were prepared through:

- RGB colour conversion.
- Resizing to 160 × 160 pixels.
- ImageNet-based normalization.
- Random horizontal flipping.
- Random rotation.
- Numerical label encoding.

Data augmentation was applied exclusively to training images.

A stratified 70:15:15 train-validation-test split was used. Exact duplicate hash overlap between the three datasets was verified to be zero.

### 3. Model Development

Two pretrained convolutional neural network architectures were evaluated:

- ResNet18
- MobileNetV3-Small

Transfer learning was implemented by freezing pretrained feature extraction layers and replacing the final classification layer with a nine-class output layer.

### 4. Training Configuration

| Parameter | Configuration |
|---|---|
| Image Size | 160 × 160 |
| Batch Size | 64 |
| Initial Learning Rate | 0.001 |
| Optimizer | Adam |
| Loss Function | Weighted CrossEntropyLoss |
| Maximum Initial Epochs | 5 |
| Fine-Tuning Epochs | 3 |
| Early Stopping Patience | 2 |
| Random Seed | 42 |
| Training Hardware | NVIDIA Tesla T4 |
| Model Selection Metric | Validation Macro F1-score |

### 5. Model Optimization

MobileNetV3-Small demonstrated stronger validation performance than ResNet18 and was selected for further optimization.

Partial fine-tuning was performed by unfreezing the last three feature blocks and training them using a reduced learning rate.

This improved the validation Macro F1-score from 83.29% to 86.35%.

## Comparative Model Performance

Performance of the best validation checkpoint for each experimental configuration:

| Model | Validation Accuracy | Validation Macro F1 |
|---|---:|---:|
| ResNet18 | 84.74% | 80.73% |
| MobileNetV3-Small | 86.33% | 83.29% |
| **Fine-tuned MobileNetV3-Small** | **88.96%** | **86.35%** |

Fine-tuning resulted in:

- 2.63 percentage points improvement in validation accuracy.
- 3.06 percentage points improvement in validation Macro F1-score.

## Final Test Performance

The selected fine-tuned MobileNetV3-Small model was evaluated on 4,901 held-out test images.

| Metric | Result |
|---|---:|
| Test Accuracy | **89.25%** |
| Macro Precision | 86.24% |
| Macro Recall | 87.30% |
| Macro F1-score | **86.75%** |

### Class-wise Performance

| Waste Category | F1-Score |
|---|---:|
| Textile | 96% |
| Organic | 94% |
| Battery | 93% |
| Glass | 88% |
| Cardboard | 86% |
| Paper | 86% |
| Metal | 83% |
| Plastic | 82% |
| Trash | 73% |

Class-wise scores are rounded to the nearest percentage point.

### Confusion Matrix

![Confusion Matrix](final_confusion_matrix.png)

The confusion matrix indicates that visually similar materials, particularly glass and plastic, and paper and cardboard, remain challenging classification cases.

## Confidence-Based Sorting

The system incorporates a confidence threshold selected using the validation dataset.

Predictions below the selected threshold are flagged for manual review rather than automatically assigned to a simulated waste sorting bin.

| Metric | Test Result |
|---|---:|
| Confidence Threshold | 0.45 |
| Automatic Classification Coverage | 97.27% |
| Accepted Prediction Accuracy | 90.77% |
| Manual Review Rate | 2.73% |

Of the 4,901 test images, 4,767 were accepted for automatic classification and 134 were flagged for manual review.

This demonstrates the trade-off between automated classification coverage and prediction reliability.

Confidence scores represent model outputs and should not be interpreted as guaranteed or calibrated probabilities of correctness.

## Application Features

The Streamlit application provides three main sections:

### Waste Classifier

- Single and batch image classification.
- Predicted waste material category.
- Prediction confidence score.
- Class probability visualization.
- Simulated sorting recommendations.
- Low-confidence manual review alerts.
- Downloadable CSV prediction reports.

### Model Performance

- Final evaluation metrics.
- Comparative model analysis.
- Confusion matrix visualization.
- Class-wise classification report.
- Confidence-based sorting statistics.

### About Project

- Dataset information.
- Research methodology.
- Technical implementation.
- Model limitations.

## Repository Structure

```text
EcoSort-AI/
├── app.py
├── requirements.txt
├── model.pth
├── model_config.json
├── final_metrics.json
├── classification_report.csv
├── model_comparison.csv
├── final_confusion_matrix.png
└── README.md
```

## Installation and Usage

### 1. Download the repository

Clone this repository or download it as a ZIP file and extract its contents.

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

The supplied dependencies target a compatible CPU-only PyTorch environment. Use a Python version supported by the pinned packages.

### 3. Run the application

```bash
streamlit run app.py
```

### 4. Open the application

Navigate to the local Streamlit URL displayed in your terminal, typically:

```text
http://localhost:8501
```

Upload an image to generate a material classification prediction.

The trained model is included in the repository, so retraining is not required to run inference.

## Research Contributions

- Independent identification of duplicate records and conflicting labels within a merged benchmark dataset.
- Comparative evaluation of two pretrained convolutional neural network architectures.
- Experimental improvement of model performance through partial fine-tuning.
- Application of weighted loss to address class imbalance.
- Validation-based confidence threshold selection.
- Deployment-oriented inference pipeline with simulated sorting and manual review functionality.

## Limitations

- Evaluation was performed on a held-out portion of the merged dataset rather than an independent industrial dataset.
- SHA-256 hashing identifies exact duplicate files but does not eliminate every possible near-duplicate image.
- The independent contribution of weighted loss was not isolated through an unweighted ablation experiment.
- Classification performance may decrease under unfamiliar lighting, complex backgrounds, and mixed-material conditions.
- The model assumes one dominant waste material per image.
- Unsupported objects can still receive high-confidence predictions.
- Sorting recommendations are simulated and are not intended to replace actual waste-management rules or safety procedures.

## Future Enhancements

- Real-world external dataset validation.
- Perceptual duplicate detection.
- Confidence calibration and out-of-distribution detection.
- Explainable AI using Grad-CAM.
- Real-time waste object detection.
- Edge deployment and inference optimization.
- Integration with smart waste segregation systems.

## Dataset Citation

Jahan, I., Tasneem, S., & Rifha, F. (2026).
*Merged Waste Classification Dataset (MWCD)*.
Mendeley Data, Version 1.

https://doi.org/10.17632/x863v66fv3.1

The dataset is published under the CC BY 4.0 licence. Appropriate attribution should be maintained when reusing the dataset, and applicable terms for its constituent datasets should also be reviewed.

## Author

**Zoya Qureshi**


GitHub: [Zoya-09](https://github.com/Zoya-09)

