
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import predict_order, validate_order


def sample_order():
    return {
        "Order_ID": "TEST001",
        "Customer_Age": 25,
        "Product_Category": "Electronics",
        "Product_Price": 1500.0,
        "Order_Quantity": 2,
        "Discount_Percentage": 10.0,
        "Customer_Previous_Returns": 1,
        "Customer_Total_Orders": 10,
        "Payment_Method": "Credit Card",
        "Delivery_Days": 4,
        "Shopping_Condition": "Regular"
    }


def test_valid_order():
    order = sample_order()
    assert validate_order(order) is True


def test_invalid_quantity():
    order = sample_order()
    order["Order_Quantity"] = -1

    try:
        validate_order(order)
        assert False
    except ValueError:
        assert True


def test_invalid_discount():
    order = sample_order()
    order["Discount_Percentage"] = 120

    try:
        validate_order(order)
        assert False
    except ValueError:
        assert True


def test_invalid_return_history():
    order = sample_order()
    order["Customer_Previous_Returns"] = 15

    try:
        validate_order(order)
        assert False
    except ValueError:
        assert True


def test_prediction_output():
    result = predict_order(sample_order())

    assert result["prediction"] in ["Return", "No Return"]
    assert 0 <= result["return_probability"] <= 1
    assert result["risk_class"] in ["High Risk", "Low Risk"]
