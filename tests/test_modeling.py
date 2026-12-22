import pandas as pd

from churn.modeling import build_candidates, build_preprocessor


def test_preprocessor_fits_mixed_numeric_and_categorical_data():
    X = pd.DataFrame(
        {
            "tenure": [1, 2, 3, 4],
            "MonthlyCharges": [10.0, 20.0, 30.0, 40.0],
            "Contract": ["Month-to-month", "One year", "Two year", "Month-to-month"],
        }
    )
    preprocessor = build_preprocessor(list(X.columns))
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] > X.shape[1]


def test_candidates_include_reference_and_two_models():
    candidates = build_candidates(
        ["tenure", "MonthlyCharges", "Contract", "InternetService"]
    )
    assert set(candidates) == {
        "baseline_prior",
        "logistic_regression",
        "random_forest",
    }
    for pipeline in candidates.values():
        assert "preprocessor" in pipeline.named_steps
        assert "classifier" in pipeline.named_steps
