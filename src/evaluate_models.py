import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_pipeline(model, numeric_features, categorical_features):
    """Build a preprocessing and regression pipeline.

    Parameters
    ----------
    model : estimator
        Scikit-learn regression estimator.
    numeric_features : list[str]
        Names of numeric predictor columns.
    categorical_features : list[str]
        Names of categorical predictor columns.

    Returns
    -------
    Pipeline
        A pipeline containing preprocessing steps and the regression model.
    """

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def evaluate_models(
    x_train,
    y_train,
    x_test,
    y_test,
    models,
    numeric_features,
    categorical_features,
    seed=522,
):
    """Compare regression models and evaluate the selected model.

    Parameters
    ----------
    x_train : pandas.DataFrame
        Training predictor data.
    y_train : pandas.Series
        Training target values.
    x_test : pandas.DataFrame
        Held-out predictor data.
    y_test : pandas.Series
        Held-out target values.
    models : dict[str, estimator]
        Candidate regression models keyed by model name.
    numeric_features : list[str]
        Names of numeric predictor columns.
    categorical_features : list[str]
        Names of categorical predictor columns.
    seed : int, default=522
       Random seed used to shuffle the cross-validation folds.

    Returns
    -------
    tuple
       A tuple containing the score table, selected model name, fitted
       selected-model pipeline, and selected-model test predictions.

    Raises
    ------
    ValueError
        If the training predictors and target have different lengths.
    """

    cross_validation = KFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )

    results = []

    for model_name, model in models.items():
        pipeline = build_pipeline(
            model,
            numeric_features,
            categorical_features,
        )

        cv_scores = cross_val_score(
            pipeline,
            x_train,
            y_train,
            cv=cross_validation,
            scoring="neg_root_mean_squared_error",
        )

        results.append(
            {
                "model": model_name,
                "cv_rmse": -cv_scores.mean(),
            }
        )

    scores = pd.DataFrame(results).sort_values("cv_rmse")
    best_model_name = scores.iloc[0]["model"]

    best_pipeline = build_pipeline(
        models[best_model_name],
        numeric_features,
        categorical_features,
    )
    best_pipeline.fit(x_train, y_train)

    best_predictions = best_pipeline.predict(x_test)
    best_test_rmse = np.sqrt(mean_squared_error(y_test, best_predictions))

    scores["test_rmse"] = np.nan
    scores.loc[scores["model"] == best_model_name, "test_rmse"] = best_test_rmse
    scores["n_train"] = len(x_train)
    scores["n_test"] = len(x_test)

    return scores, best_model_name, best_pipeline, best_predictions
