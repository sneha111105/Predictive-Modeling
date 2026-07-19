# Customer Churn Prediction using Machine Learning

## Overview
This project is an end-to-end Machine Learning pipeline designed to predict customer churn. It generates a synthetic churn dataset, performs data preprocessing (handling missing values, duplicates, label encoding, scaling, and splitting), trains multiple classification models (Logistic Regression, Decision Tree, and Random Forest), compares their performance, prints feature importances, and saves the best-performing model.

## Installation
Ensure you have Python installed. Install the dependencies using pip:
```bash
pip install -r requirements.txt
```

## Folder Structure
```
Predictive-Modeling/
│── data/
│   └── churn_data.csv          # Generated/Loaded Customer Churn Dataset
│── models/
│   └── best_model.pkl          # Pickle file of the best performing model
│── reports/
│   ├── model_comparison.csv    # Saved model evaluation metrics
│   ├── *_confusion_matrix.png  # Confusion matrix plots
│   └── *_roc_curve.png         # ROC curve plots
│── notebooks/
│── src/
│   ├── preprocess.py           # Data handling, cleaning, encoding, scaling, split
│   ├── train.py                # Model definition and training helper functions
│   ├── evaluate.py             # Accuracy, F1, precision, recall, confusion matrix, ROC plots
│   └── utils.py                # Folder creation and synthetic dataset generation
│── main.py                     # Project execution entrypoint
│── requirements.txt            # Required packages list
│── README.md                   # Project documentation
│── .gitignore                  # Git untracked files setup
```

## Features
- Modular implementation separating preprocessing, training, evaluation, and utilities.
- Missing values handled using median imputation for numerical data and mode imputation for categorical data.
- Categorical data encoded using `LabelEncoder`.
- Scaled numerical features using standard scaling (`StandardScaler`).
- Train/Test Split configured to 80/20 with stratified target variable distributions.
- Training of three key classifiers: Logistic Regression, Decision Tree, and Random Forest.
- Computes Accuracy, Precision, Recall, F1 Score, Confusion Matrix, and ROC-AUC curve plots.
- Renders and saves evaluations plots into `reports/` automatically.
- Feature importance analysis printed for tree-based models.

## Results
After execution, results of the comparison are saved to `reports/model_comparison.csv` and details of the best model are saved. In synthetic trials, Random Forest and Decision Tree classifiers tend to lead the performance due to non-linear rules embedded within feature dependencies.

## Future Improvements
- Implement hyperparameter tuning (e.g., Grid Search / Random Search).
- Explore advanced boosting models (e.g., XGBoost, LightGBM).
- Introduce cross-validation for more robust performance estimates.
- Incorporate SMOTE or class weighting techniques to address data imbalance.
