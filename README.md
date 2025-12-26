# Fake News Detector using Machine Learning

This project implements a fake news detection system using classical machine learning and natural language processing techniques. The model classifies news headlines as real or fake based on textual patterns and source information.

## Problem Statement

The spread of fake news poses serious social and political risks. This project aims to build a lightweight, interpretable, and efficient machine learning model to detect fake news using headline-level text features.

## Dataset

The dataset is sourced from Kaggle and contains labeled news articles with the following relevant fields:

- `title` – news headline
- `source_domain` – publishing website
- `real` – label indicating whether the news is real (1) or fake (0)

Rows with missing values are removed before training.

## Methodology

The project follows a standard machine learning pipeline:

### Data Preparation
- Selected relevant columns (`title`, `source_domain`, `real`)
- Removed rows with missing values
- Combined title and source domain into a single text feature

### Feature Engineering
- Used TF-IDF (Term Frequency–Inverse Document Frequency) to convert text into numerical features
- Applied unigrams and bigrams
- Limited vocabulary size to control overfitting

### Model
- Logistic Regression classifier
- Class weighting applied to address dataset imbalance

### Training and Evaluation
- 80/20 train-test split with stratification
- Evaluated using accuracy, precision, recall, F1-score, and confusion matrix

## Results

- Accuracy: ~87%
- Strong recall for real news and improved detection of fake news
- Model generalizes well on unseen data

