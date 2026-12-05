
from pathlib import Path
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent

bundle = joblib.load(
    BASE_DIR / "models" / "production_model.joblib"
)

model = bundle["model"]
preprocessor = bundle["preprocessor"]

FEATURE_COLUMNS = bundle["feature_columns"]

app = FastAPI(
    title="E-Commerce Product Return Prediction API",
    description="Predicts whether an e-commerce order is likely to be returned.",
    version="1.0"
)


class OrderInput(BaseModel):

    Order_ID: str

    Customer_Age: int = Field(ge=18, le=100)

    Product_Category: str

    Product_Price: float = Field(gt=0)

    Order_Quantity: int = Field(gt=0)

    Discount_Percentage: float = Field(ge=0, le=100)

    Customer_Previous_Returns: int = Field(ge=0)

    Customer_Total_Orders: int = Field(gt=0)

    Payment_Method: str

    Delivery_Days: int = Field(gt=0)

    Shopping_Condition: str

    def validate_history(self):

        if self.Customer_Previous_Returns > self.Customer_Total_Orders:
            raise ValueError(
                "Previous returns cannot exceed previous orders"
            )

        if self.Shopping_Condition not in ["Regular", "Festival"]:
            raise ValueError(
                "Shopping condition must be Regular or Festival"
            )


def validate_order(order):

    if order["Order_Quantity"] <= 0:
        raise ValueError("Order quantity must be positive")

    if not 0 <= order["Discount_Percentage"] <= 100:
        raise ValueError("Discount must be between 0 and 100")

    if order["Product_Price"] <= 0:
        raise ValueError("Product price must be positive")

    if order["Customer_Total_Orders"] <= 0:
        raise ValueError("Previous order count must be positive")

    if order["Customer_Previous_Returns"] < 0:
        raise ValueError("Previous returns cannot be negative")

    if order["Customer_Previous_Returns"] > order["Customer_Total_Orders"]:
        raise ValueError("Previous returns cannot exceed previous orders")

    if order["Shopping_Condition"] not in ["Regular", "Festival"]:
        raise ValueError("Invalid shopping condition")

    return True


def predict_order(order):

    validate_order(order)

    df = pd.DataFrame([order])

    df["Order_Value"] = (
        df["Product_Price"]
        * df["Order_Quantity"]
        * (1 - df["Discount_Percentage"] / 100)
    )

    df["Previous_Return_Rate"] = (
        df["Customer_Previous_Returns"]
        / df["Customer_Total_Orders"]
    )

    df["High_Discount"] = (
        df["Discount_Percentage"] >= 30
    ).astype(int)

    df["Bulk_Order"] = (
        df["Order_Quantity"] >= 3
    ).astype(int)

    X = df[FEATURE_COLUMNS]

    X_processed = preprocessor.transform(X)

    prediction = int(model.predict(X_processed)[0])

    probabilities = model.predict_proba(X_processed)[0]

    return_probability = float(probabilities[1])

    if return_probability >= 0.5:
        risk_class = "High Risk"
    else:
        risk_class = "Low Risk"

    return {
        "order_id": order["Order_ID"],
        "prediction": "Return" if prediction == 1 else "No Return",
        "return_probability": round(return_probability, 4),
        "risk_class": risk_class,
        "shopping_condition": order["Shopping_Condition"]
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": bundle["model_name"]
    }


@app.post("/predict")
def predict(order: OrderInput):

    try:
        order_dict = order.model_dump() if hasattr(order, "model_dump") else order.dict()
        order_data = predict_order(order_dict)

        return order_data

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

