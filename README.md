# Fake News Detector using Machine Learning

This project implements a fake news detection system using classical machine learning and natural language processing techniques. The model classifies news headlines as real or fake based on textual patterns and source information.

---

## Problem Statement

The spread of fake news poses serious social and political risks. The goal of this project is to build a lightweight and interpretable machine learning model that can identify fake news headlines using text-based features.

---

## Dataset

The dataset is sourced from Kaggle and contains labeled news articles with the following relevant fields:
- `title` – news headline
- `source_domain` – publishing website
- `real` – label indicating whether the news is real (1) or fake (0)

Rows with missing values in these fields are removed before training.

---

## Approach

The project follows a standard machine learning pipeline:

1. **Data Cleaning**
   - Removed rows with missing titles, source domains, or labels
   - Combined `title` and `source_domain` into a single text feature

2. **Feature Extraction**
   - Used TF-IDF (Term Frequency–Inverse Document Frequency) to convert text into numerical features
   - Limited vocabulary size to control overfitting and computational cost

3. **Model**
   - Logistic Regression classifier
   - Class weighting applied to address dataset imbalance and improve fake news recall

4. **Train-Test Split**
   - 80/20 split with stratification to preserve class distribution

---

## Evaluation and Validation

Model performance is evaluated using:
- Accuracy
- Precision, Recall, and F1-score
- Confusion Matrix

To ensure the model is not relying on shortcuts or data leakage, the following validation checks are included:
- Dummy classifier baseline comparison
- Feature weight inspection
- Label shuffling test

These checks confirm that the model learns meaningful patterns rather than exploiting dataset biases.

---

## Results

- Accuracy: ~87%
- Fake news recall improved significantly after class weighting
- Performance is substantially higher than a majority-class baseline
- Shuffled-label accuracy drops to baseline levels, ruling out data leakage

This indicates a reliable and generalizable model given the limitations of headline-only data.

---

