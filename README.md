# Spam Email Classifier

## Description

This project classifies emails into Spam or Ham using Machine Learning.

Algorithm Used:
- TF-IDF Vectorizer
- Multinomial Naive Bayes

## Features

- Reads dataset from CSV
- Converts text into numerical features
- Trains ML model
- Predicts Spam or Ham
- Displays accuracy
- Shows classification report
- Tests custom emails

## Technologies

- Python
- Pandas
- Scikit-learn
- Machine Learning
- NLP

## Run

From PowerShell in the project folder:

```powershell
cd C:\sapm_classifier
& 'C:/Users/lenovo/anaconda3/python.exe' main.py
```

A GUI window will open so you can paste your email text and check whether it is spam.

Expected Accuracy

90% approximately depending on train-test split.