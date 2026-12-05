# E-Commerce Product Return Prediction

## 1. Project Overview

This project predicts whether an e-commerce order is likely to be returned.
The prediction is made at order placement using customer history, product
details, discounts, payment method, delivery time, and shopping condition.

The system also considers changes in customer and order patterns during
festival shopping.

## 2. Objectives

- Predict product returns as Return or No Return.
- Compare models trained using different data versions.
- Handle regular and festival shopping conditions.
- Automate model training and evaluation.
- Deploy the selected model using FastAPI.
- Test the API and automate testing using GitHub Actions.

## 3. Dataset Versions

- V1: Regular shopping data.
- V2: Additional festival shopping data.
- Held-out test data: Separate evaluation data containing regular and
  festival shopping records.

## 4. Feature Engineering

The project creates the following features:

- Order_Value
- Previous_Return_Rate
- High_Discount
- Bulk_Order

## 5. Machine Learning Models

- Logistic Regression: V1 baseline model.
- Random Forest: V2 model trained with additional festival data.

The production model is selected using validation F1-score.

## 6. MLOps Tools

- Python
- Pandas and NumPy
- Scikit-learn
- MLflow
- Prefect
- FastAPI
- Pytest
- GitHub Actions

## 7. API Endpoints

GET /health
Checks whether the API and model are available.

POST /predict
Accepts order information and returns:

- Return or No Return prediction
- Return probability
- Risk classification
- Shopping condition

## 8. Run the API

Install dependencies:

    pip install -r requirements.txt

Start the API from the project directory:

    uvicorn app:app --host 127.0.0.1 --port 8000

API documentation:

    http://127.0.0.1:8000/docs

## 9. Run Tests

    pytest tests/ -v

## 10. Project Structure

    ecommerce_return_prediction/
        data/
            raw/
            processed/
        features/
        models/
        src/
        tests/
        reports/
        screenshots/
        .github/
            workflows/
        app.py
        requirements.txt

## 11. Conclusion

The project demonstrates an end-to-end MLOps workflow for e-commerce
product return prediction, including data versioning, feature engineering,
model training, evaluation, workflow orchestration, API deployment,
automated testing, and continuous integration.