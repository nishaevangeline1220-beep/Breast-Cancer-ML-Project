# Breast Cancer Classification Using Machine Learning

## Project Overview

This project focuses on classifying breast cancer cases as **Benign** or **Malignant** using machine learning techniques.

The project uses the Wisconsin Breast Cancer Dataset and explores how machine learning algorithms can identify patterns in cell nucleus measurements.

A Random Forest classifier is used to build an interactive prediction application using Streamlit.

## Objectives

- Explore and understand the breast cancer dataset.
- Perform data analysis and visualization.
- Train and evaluate machine learning models.
- Compare Logistic Regression and Random Forest.
- Identify important features influencing model predictions.
- Develop an interactive web application for classification.

## Dataset

**Dataset:** Wisconsin Breast Cancer Dataset

- Total samples: 569
- Total features: 30
- Classes: Benign and Malignant

The dataset is obtained from the Scikit-learn library.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

## Machine Learning Models

Two classification algorithms were implemented:

1. Logistic Regression
2. Random Forest Classifier

### Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 96.49% |
| Random Forest | 97.37% |

Random Forest achieved the higher accuracy on the selected test split.

The dataset was divided into 80% training data and 20% testing data.

## Feature Importance

Random Forest feature importance was used to identify influential measurements.

The top features included:

- Worst area
- Worst concave points
- Worst radius
- Worst perimeter
- Mean concave points

## Web Application

An interactive application was developed using Streamlit.

Users can enter the 30 measurement values and view the model's predicted classification and estimated class probabilities.

## Project Structure

```text
Breast-Cancer-ML-Project/
│
├── app.py
├── dataset_analysis.py
├── first_program.py
├── breast_cancer_model.pkl
├── feature_names.pkl
├── requirements.txt
├── README.md
└── Figure_confusion_matrix.png
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Breast-Cancer-ML-Project
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your web browser.

## Learning Outcomes

Through this project, I gained experience in:

- Exploratory Data Analysis
- Data preprocessing
- Feature scaling
- Classification algorithms
- Model evaluation
- Feature importance analysis
- Building interactive applications using Streamlit

## Disclaimer

This project is developed strictly for educational and academic purposes. It is not a clinically validated diagnostic tool and must not be used for medical diagnosis or treatment decisions.