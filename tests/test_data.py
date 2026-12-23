import pandas as pd
import pytest

from churn.data import prepare_dataset


def sample_data():
    return pd.DataFrame(
        {
            "customerID": [f"C{i:03d}" for i in range(12)],
            "gender": ["Female", "Male"] * 6,
            "SeniorCitizen": [0, 1] * 6,
            "Partner": ["Yes", "No"] * 6,
            "Dependents": ["No", "Yes"] * 6,
            "tenure": [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22],
            "PhoneService": ["Yes"] * 12,
            "MultipleLines": ["No", "Yes"] * 6,
            "InternetService": ["DSL", "Fiber optic", "No"] * 4,
            "OnlineSecurity": ["No", "Yes", "No internet service"] * 4,
            "OnlineBackup": ["No", "Yes", "No internet service"] * 4,
            "DeviceProtection": ["No", "Yes", "No internet service"] * 4,
            "TechSupport": ["No", "Yes", "No internet service"] * 4,
            "StreamingTV": ["No", "Yes", "No internet service"] * 4,
            "StreamingMovies": ["No", "Yes", "No internet service"] * 4,
            "Contract": ["Month-to-month", "One year", "Two year"] * 4,
            "PaperlessBilling": ["Yes", "No"] * 6,
            "PaymentMethod": ["Electronic check", "Mailed check"] * 6,
            "MonthlyCharges": [20.0 + i for i in range(12)],
            "TotalCharges": ["", "40", "120", "240", "400", "600", "800", "980", "1200", "1400", "1600", "1800"],
            "Churn": ["Yes", "No"] * 6,
        }
    )


def test_prepare_dataset_excludes_identifier_and_maps_target():
    X, y, ids, quality = prepare_dataset(sample_data())
    assert "customerID" not in X.columns
    assert "Churn" not in X.columns
    assert y.tolist() == [1, 0] * 6
    assert ids.iloc[0] == "C000"
    assert X.loc[0, "TotalCharges"] == 0.0
    assert quality["totalcharges_missing_before_rule"] == 1


def test_totalcharges_missing_with_nonzero_tenure_is_rejected():
    data = sample_data()
    data.loc[1, "TotalCharges"] = ""
    with pytest.raises(ValueError, match="tenure diferente de zero"):
        prepare_dataset(data)


def test_duplicate_customer_id_is_rejected():
    data = sample_data()
    data.loc[1, "customerID"] = data.loc[0, "customerID"]
    with pytest.raises(ValueError, match="duplicados"):
        prepare_dataset(data)


def test_invalid_target_label_is_rejected():
    data = sample_data()
    data.loc[0, "Churn"] = "Unknown"
    with pytest.raises(ValueError, match="Valores inesperados"):
        prepare_dataset(data)


def test_invalid_nonblank_totalcharges_is_rejected_even_when_tenure_is_zero():
    data = sample_data()
    data.loc[0, "TotalCharges"] = "valor inválido"
    with pytest.raises(ValueError, match="não numéricos"):
        prepare_dataset(data)


def test_blank_customer_id_is_rejected():
    data = sample_data()
    data.loc[0, "customerID"] = "   "
    with pytest.raises(ValueError, match="vazios"):
        prepare_dataset(data)


def test_senior_citizen_only_accepts_documented_binary_codes():
    data = sample_data()
    data.loc[0, "SeniorCitizen"] = 2
    with pytest.raises(ValueError, match="códigos 0 e 1"):
        prepare_dataset(data)
