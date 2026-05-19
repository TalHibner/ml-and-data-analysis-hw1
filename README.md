# Machine Learning & Data Analysis - Homework 1: Linear Regression

## Overview
This assignment implements linear regression from scratch using NumPy and Pandas. The goal is to predict housing prices in King County, USA using 18 features from a dataset of 5,000 observations.

## Contents
- **hw1.py** - Core implementation of linear regression functions (preprocessing, cost calculation, gradient descent, etc.)
- **hw1.ipynb** - Jupyter notebook with step-by-step instructions and testing
- **data.csv** - Housing price dataset (King County, USA)
- **other/** - Backup copies of the above files

## Key Components
1. **Data Preprocessing** - Mean normalization of features and labels
2. **Bias Trick** - Adding bias term to input data
3. **Linear Regression** - Implementation of cost function and gradient descent
4. **Model Training & Evaluation** - Training the model and measuring performance

## Requirements
- Python 3.x
- NumPy >= 1.15.4
- Pandas
- Matplotlib

## Usage
Run the Jupyter notebook (`hw1.ipynb`) to:
- Load and explore the dataset
- Preprocess the data
- Train the linear regression model
- Evaluate performance

## Notes
- Code is optimized for efficiency using vectorized NumPy operations
- Only Python Standard Library, NumPy, and Pandas are used
- Automatic grading based on `hw1.py` implementation
