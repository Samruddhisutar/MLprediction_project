# Heart Failure Prediction Using Ensemble Machine Learning

A comprehensive machine learning pipeline for predicting heart failure outcomes using clinical data. This project implements ensemble methods combining Decision Trees, Logistic Regression, and Support Vector Machines to achieve robust mortality prediction for clinical decision support.

## Project Overview

This project analyzes the UCI Heart Failure Clinical Records Dataset to predict patient mortality using multiple machine learning approaches. The ensemble model achieves **83.33% accuracy** with **88.1% sensitivity** and **72.2% specificity**, making it suitable for clinical applications where both precision and recall are critical.

### Key Features
- **Comprehensive Data Preprocessing**: Outlier detection, missing value imputation, feature engineering
- **Multiple ML Models**: Decision Trees, Logistic Regression, SVM with hyperparameter tuning
- **Ensemble Methods**: Bagging and majority voting for improved predictions
- **Clinical Validation**: Cross-validation and holdout testing for robust evaluation
- **Feature Engineering**: Log transformations and normalization for optimal model performance

## Results Summary

| Model | Accuracy | Sensitivity (TPR) | Specificity (TNR) |
|-------|----------|-------------------|-------------------|
| Decision Tree (Bagged) | 83.33% | 90.48% | 66.67% |
| Logistic Regression | 80.00% | 76.19% | 88.89% |
| SVM | 79.17% | 83.33% | 72.22% |
| **Ensemble Model** | **83.33%** | **88.10%** | **72.20%** |

## Dataset

**Source**: [UCI Heart Failure Clinical Records Dataset](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records)

**Description**: 299 patients with heart failure collected at the Faisalabad Institute of Cardiology and Allied Hospital in Pakistan.

### Features (13 variables):
- **Demographics**: Age, Sex
- **Clinical Measurements**: Ejection Fraction, Serum Creatinine, Serum Sodium, Creatinine Phosphokinase, Platelets
- **Medical Conditions**: Anemia, Diabetes, High Blood Pressure, Smoking
- **Follow-up**: Time (follow-up period)
- **Target**: DEATH_EVENT (0 = alive, 1 = death)

## Technical Implementation

### Data Preprocessing
1. **Outlier Detection**: IQR method for continuous variables
2. **Missing Value Treatment**: Mean imputation for platelets (artificially introduced)
3. **Feature Engineering**: Log transformations for skewed distributions
4. **Normalization**: Min-Max scaling for numerical features
5. **Encoding**: One-hot encoding for categorical variables

### Model Development
- **Decision Trees**: CART with complexity parameter tuning and pruning
- **Logistic Regression**: Backward stepwise selection with AIC criterion
- **Support Vector Machine**: Linear and RBF kernels with grid search optimization
- **Ensemble**: Majority voting combining all three models

### Validation Strategy
- **Cross-Validation**: 5-fold CV for unbiased performance estimation
- **Holdout Method**: 80-20 train-validation split
- **Performance Metrics**: Accuracy, Sensitivity, Specificity, Confusion Matrix

## Requirements

```r
# Required R packages
library(readr)
library(ggplot2)
library(tidyverse)
library(dplyr)
library(corrplot)
library(gridExtra)
library(rpart)
library(rpart.plot)
library(caret)
library(gmodels)
library(e1071)
library(caTools)
library(ipred)
library(tidyr)
```

## Key Findings

### Clinical Insights
- **Most Predictive Features**: Log transformation of time, serum creatinine, ejection fraction, and age
- **Feature Correlations**: Strong negative correlation between serum creatinine and ejection fraction (-0.86)
- **Risk Factors**: Lower ejection fraction and higher serum creatinine levels associated with higher mortality risk

### Model Performance
- **Ensemble Advantage**: Combining multiple models improved robustness and reduced overfitting
- **Clinical Applicability**: High sensitivity (88.1%) ensures good detection of at-risk patients
- **Balanced Performance**: Reasonable specificity (72.2%) minimizes false positives

## Visualizations

The project includes comprehensive visualizations:
- Distribution analysis of clinical features
- Correlation matrices for feature relationships
- Decision tree visualization for interpretability
- Model performance comparison charts
- ROC curves and confusion matrices
