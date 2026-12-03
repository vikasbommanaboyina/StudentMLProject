
# Student Performance Predictor

## Project Overview

The Student Performance Predictor is a Machine Learning regression
project that predicts a student's Mathematics examination score
using demographic information and Reading and Writing scores.

The project demonstrates an end-to-end Machine Learning workflow,
including data analysis, preprocessing, model training, evaluation
and deployment using Streamlit.

## Problem Statement

Predict the Mathematics score of a student based on seven input
features:

- Gender
- Race / Ethnicity
- Parental Level of Education
- Lunch Type
- Test Preparation Course
- Reading Score
- Writing Score

Target variable: math_score

## Dataset

- Total records: 1,000
- Total columns: 8
- Training records: 800
- Testing records: 200

Dataset source:
https://github.com/krishnaik06/mlproject

## Technologies Used

- Python 3.11
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Git and GitHub

## Project Workflow

1. Exploratory Data Analysis
2. Data Ingestion
3. Data Transformation
4. Feature Encoding and Scaling
5. Model Training
6. Hyperparameter Tuning
7. Model Evaluation
8. Prediction Pipeline
9. Streamlit Application

## Models Evaluated

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- AdaBoost Regressor

## Model Performance

Best model: Linear Regression

Five-fold cross-validation RMSE: 5.4264

Test-set evaluation:

- R2 Score: 0.8804
- Mean Absolute Error: 4.2148
- Root Mean Squared Error: 5.3940

These results represent the current held-out test split.

## Project Structure

StudentMLProject/
|
|-- artifacts/
|   |-- model.pkl
|   |-- preprocessor.pkl
|   |-- model_comparison.csv
|
|-- notebook/
|   |-- data/
|   |   |-- stud.csv
|   |-- 1.0-EDA.ipynb
|
|-- src/
|   |-- components/
|   |   |-- data_ingestion.py
|   |   |-- data_transformation.py
|   |   |-- model_trainer.py
|   |
|   |-- pipeline/
|   |   |-- predict_pipeline.py
|   |
|   |-- utils.py
|
|-- requirements.txt
|-- setup.py
|-- streamlit_app.py
|-- README.md
|-- .gitignore

## Installation

Clone the repository:

git clone https://github.com/vikasbommanaboyina/StudentMLProject.git

Navigate into the project:

cd StudentMLProject

Create and activate a Conda environment:

conda create -n studentml python=3.11

conda activate studentml

Install dependencies:

pip install -r requirements.txt

Install the local package:

pip install -e .

## Run the Application

Execute:

streamlit run streamlit_app.py

The application will open in your browser.

## Model Limitations

The prediction is an estimate based on patterns learned from
the available dataset. It is not a guaranteed examination result
or a causal assessment of student ability.
