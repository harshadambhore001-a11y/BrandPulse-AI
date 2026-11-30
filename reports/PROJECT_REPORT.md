# BrandPulse AI — Project Report

## Introduction
BrandPulse AI demonstrates sentiment analysis of short customer messages, assigning Positive, Negative, or Neutral labels.

## Objectives
- Clean social-media-style text using regular expressions.
- Convert text to numerical features using TF-IDF.
- Train a Logistic Regression classifier.
- Evaluate with Accuracy, Precision, Recall, F1-score and a Confusion Matrix.
- Provide an interactive Streamlit dashboard.

## Dataset
The included CSV contains a small illustrative set of labelled messages so the project runs immediately without downloading a dataset. It is not Sentiment140 and cannot support reliable real-world performance claims.

## Methodology
Text is lowercased; URLs, mentions, hashtag markers and non-text symbols are removed. TF-IDF creates unigram and bigram features. Logistic Regression is trained on a stratified train/test split. Evaluation metrics are saved to `models/metrics.json`.

## Results
Run `python train_model.py` and use the measured scores printed in the terminal and saved in `models/metrics.json`. Report the actual values rather than inventing benchmark results.

## Dashboard
The app predicts sentiment for user-entered messages, displays model probabilities and plots the sentiment distribution of the included sample.

## Limitations and Future Scope
The dataset is small; no live Twitter/X feed is connected; no LSTM model is trained. Future work: use Sentiment140 or another suitable labelled dataset, add spaCy/NLTK lemmatization and stop-word processing, train an LSTM with TensorFlow/Keras, compare both models on the same test data, and add timestamp-based trend monitoring.

## Conclusion
This project demonstrates a working classical NLP pipeline and interactive dashboard.
