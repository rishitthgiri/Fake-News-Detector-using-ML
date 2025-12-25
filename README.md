# Fake News Detector using Machine Learning

This project implements a fake news detection system using classical machine learning and natural language processing techniques. The model classifies news headlines as real or fake based on textual patterns and source information.

## Problem Statement

The spread of fake news poses serious social and political risks. The goal of this project is to build a lightweight and interpretable machine learning model that can identify fake news headlines using text-based features.

## Dataset

The dataset is sourced from Kaggle and contains labeled news articles with the following relevant fields:

- `title` – news headline
- `source_domain` – publishing website
- `real` – label indicating whether the news is real (1) or fake (0)

Rows with missing values are removed before training.

## Approach

The project follows a standard machine learning pipeline:

1. **Data Cleaning**
   - Remove rows with missing titles, source domains, or labels
   - Combine `title` and `source_domain` into a single text feature

2. **Feature Extraction**
   - Convert text into numerical features using TF-IDF (Term Frequency–Inverse Document Frequency)
   - Limit vocabulary size to control overfitting and computational cost

3. **Model**
   - Logistic Regression classifier
   - Apply class weighting to improve detection of fake news

4. **Train-Test Split**
   - 80/20 split with stratification to preserve class distribution

## Evaluation

Model performance is evaluated using:

- Accuracy
- Precision, Recall, and F1-score
- Confusion Matrix

Validation checks include:

- Dummy classifier baseline comparison
- Feature weight inspection
- Shuffled-label test

These ensure the model is learning meaningful patterns, not shortcuts.

## Results

- Accuracy: ~87%
- Improved recall for fake news after class weighting
- Performance higher than majority-class baseline
- Shuffled-label accuracy drops to baseline levels, confirming model reliability 


