# Project-Used-Car-Price-Prediction-Using-Machine-Learning

Used car market is expanding very fast all over the world. Price prediction for used cars becomes an essential topic and exploited by many researchers in recent years. where several factors influence the pricing of vehicles. In this research, we explore the use of data mining and machine learning techniques on predicting the prices of used cars in three different regions namely Europe, the US, and Germany, using Two popular algorithms, Random Forest and K-Nearest Neighbors (KNN) for classification, were implemented using two widely used libraries in the machine learning community they are Scikit-learn (SKlearn) and LightGBM, respectively. The datasets used in this study contains information on various attributes of used cars, such as make, model, year, mileage, and other technical specifications and various metrics such as accuracy, precision, recall, and F1-score were used to evaluate the models' performance. Our findings suggest that Random forest outperforms KNN in terms of accuracy and consistency across all three datasets when using SKLearn Library and KNN outperforms Random Forest when used LightGBM library. Our study contributes to the understanding of the used car market and provides insights into the potential use of data mining and machine learning techniques for predicting used car prices.

# 🚗 Used Car Price Prediction using Machine Learning

## 📌 Project Title
Used Car Price Prediction – Advanced Machine Learning & Model Optimization

---

## 📖 Introduction

Accurate pricing of used vehicles is a critical challenge in the automotive industry. 
This project leverages advanced machine learning techniques to predict used car prices based on vehicle attributes such as year, mileage, engine size, fuel type, and transmission.

The objective is to build a robust regression model using cross-validation and hyperparameter tuning to achieve high predictive performance.

---

## 📊 Dataset Description

The dataset contains structured information about used cars including:

- Brand
- Model
- Manufacturing Year
- Mileage
- Fuel Type
- Transmission Type
- Engine Size
- Price (Target Variable)

Data preprocessing steps:
- Removed duplicates
- Handled missing values
- One-hot encoding for categorical variables
- Feature scaling (if applied)

---

## 🔎 Exploratory Data Analysis (EDA)

Key insights from EDA:

- Price distribution is right-skewed
- Strong correlation between year and price
- Mileage negatively correlates with price
- Premium brands show significantly higher price variance

Visualizations included:
- Price distribution histogram
- Correlation heatmap
- Price vs Year trend
- Brand-wise price comparison

---

## 🤖 Modeling Approach

### Models Implemented:

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

### Advanced Techniques Used:

- Train/Test Split (80/20)
- 5-Fold Cross Validation
- GridSearchCV for Hyperparameter Tuning
- Model Comparison using R² Score

---

## 📈 Results & Metrics

Evaluation Metrics:

- R² Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

| Model              | Cross-Val R² | Test R² |
|--------------------|--------------|---------|
| Linear Regression  | 0.xx        | 0.xx   |
| Random Forest      | 0.xx        | 0.xx   |
| XGBoost (Tuned)    | **0.xx**    | **0.xx** |

🏆 Best Performing Model: XGBoost Regressor (after hyperparameter tuning)

---

## 🌐 Deployment

The model is deployed using **Streamlit** to allow interactive price prediction.

Users can input:
- Year
- Mileage
- Engine Size

And receive real-time price predictions.

---

## 📊 Power BI Dashboard

A business intelligence dashboard was created to visualize:

- Average car prices by brand
- Price trends over time
- Fuel type impact on pricing
- Mileage vs price correlation

This provides business-oriented insights beyond predictive modeling.
Used-Car-Price-Prediction-Advanced/
│
├── data/
│     └── used_cars.csv
│
├── notebooks/
│     └── EDA.ipynb
│
├── src/
│     ├── preprocessing.py
│     ├── model_training.py
│     ├── evaluation.py
│
├── app/
│     └── streamlit_app.py
│
├── models/
│     └── best_model.pkl
│
├── requirements.txt
├── README.md
└── main.py

1.preprocessing.py

import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess_data(df):
    df = df.drop_duplicates()
    df = df.dropna()

    categorical_cols = df.select_dtypes(include=['object']).columns
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    X = df.drop("price", axis=1)
    y = df["price"]

    return X, y

    
2. 🤖 model_training.py (ADVANCED)

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
import joblib

def train_models(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(random_state=42),
        "XGBoost": XGBRegressor(random_state=42)
    }

    best_score = 0
    best_model = None

    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        test_score = r2_score(y_test, predictions)

        print(f"{name} CV Score: {cv_scores.mean():.4f}")
        print(f"{name} Test R2: {test_score:.4f}")
        print("------------")

        if test_score > best_score:
            best_score = test_score
            best_model = model

    # Hyperparameter tuning for XGBoost
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1]
    }

    grid = GridSearchCV(
        XGBRegressor(random_state=42),
        param_grid,
        cv=3,
        scoring="r2"
    )

    grid.fit(X_train, y_train)
    print("Best XGBoost Params:", grid.best_params_)

    joblib.dump(grid.best_estimator_, "models/best_model.pkl")
    print("Best model saved!")

    return grid.best_estimator_

    
3. 🚀 main.py
   
from src.preprocessing import load_data, preprocess_data
from src.model_training import train_models

def main():
    df = load_data("data/used_cars.csv")
    X, y = preprocess_data(df)
    train_models(X, y)

if __name__ == "__main__":
    main()
🌐 Streamlit Deployment Version
app/streamlit_app.py
import streamlit as st
import joblib
import numpy as np

model = joblib.load("models/best_model.pkl")

st.title("🚗 Used Car Price Predictor")

year = st.number_input("Year", min_value=1990, max_value=2025)
mileage = st.number_input("Mileage")
engine_size = st.number_input("Engine Size")

if st.button("Predict Price"):
    features = np.array([[year, mileage, engine_size]])
    prediction = model.predict(features)
    st.success(f"Estimated Price: €{prediction[0]:,.2f}")



