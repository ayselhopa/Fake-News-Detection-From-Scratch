# Fake News Detection - Naive Bayes from Scratch

This repository contains a custom implementation of the **Multinomial Naive Bayes** algorithm designed to detect fake news. Unlike standard implementations that rely on pre-built libraries like `sklearn.naive_bayes`, this project constructs the probabilistic classification logic from scratch using `NumPy` and `Pandas`.

##  Project Overview
The goal of this project is to demonstrate a deep understanding of the mathematical foundations behind supervised machine learning algorithms, specifically for Natural Language Processing (NLP) tasks.

* **Core Logic:** Manual calculation of Class Priors and Feature Probabilities (Log-Likelihood).
* **Preprocessing:** TF-IDF Vectorization (using `scikit-learn`).
* **Optimization:** Implements the **Log-Sum-Exp** trick to prevent numerical underflow during probability multiplication.

##  Repository Structure
* `naive_bayes_merged.py`: The main script optimized for the merged dataset.
* `naive_bayes_cleaned.py`: An alternative implementation for the pre-cleaned dataset structure.
* `merged_labeled.csv`: The primary dataset used for training and testing.
* `data_cleaned.csv`: Secondary cleaned dataset.

##  Tech Stack
* **Python 3.x**
* **NumPy:** For high-performance matrix operations and mathematical calculations.
* **Pandas:** For data manipulation and CSV handling.
* **Scikit-Learn:** Used *strictly* for feature extraction (`TfidfVectorizer`) and data splitting.

##  Algorithmic Implementation
The `NaiveBayesClassifier` class includes:
1.  **`fit(X, y)`**: Calculates the log-probability of each word appearing in "Fake" vs "Real" news classes. applies Laplace Smoothing to handle unseen words.
2.  **`predict(X)`**: Computes the posterior probability for each document and assigns the class with the maximum likelihood.
3.  **Custom Metrics**: Includes manually coded functions for:
    * Accuracy
    * Precision
    * Recall
    * F1-Score
    * ROC-AUC Score

##  Results
The model demonstrates high performance on the test set, effectively distinguishing between reliable and unreliable news sources based on textual patterns.
