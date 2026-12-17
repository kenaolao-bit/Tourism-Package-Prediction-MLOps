
# for data manipulation
import pandas as pd

# for building the preprocessing and modeling pipeline
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# for model serialization and experiment tracking
import joblib
import mlflow

# >>> COMPLEMENT
# Resolve project paths independently of the current working directory.
from pathlib import Path
import os
import json

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEPLOYMENT_DIR = PROJECT_DIR / "deployment"
REPORT_DIR = PROJECT_DIR / "model_building" / "reports"

DEPLOYMENT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Configure MLflow through an environment variable.
# Colab: use the active Ngrok tracking URL.
# GitHub Actions: use the local MLflow server.
TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("Tourism_Package_Prediction")

print("MLflow tracking URI:", mlflow.get_tracking_uri())
print("Project directory:", PROJECT_DIR)

# <<< FIN COMPLEMENT


# Xtrain/Xtest/ytrain/ytest are downloaded from the previous job's artifact
Xtrain = pd.read_csv(PROJECT_DIR / "Xtrain.csv")
Xtest = pd.read_csv(PROJECT_DIR / "Xtest.csv")
ytrain = pd.read_csv(PROJECT_DIR / "ytrain.csv").squeeze()
ytest = pd.read_csv(PROJECT_DIR / "ytest.csv").squeeze()

# >>> COMPLEMENT
# Validate the input datasets before model training.

assert Xtrain.shape == (3302, 18), (
    f"Unexpected training dimensions: {Xtrain.shape}"
)

assert Xtest.shape == (826, 18), (
    f"Unexpected testing dimensions: {Xtest.shape}"
)

assert list(Xtrain.columns) == list(Xtest.columns), (
    "Training and testing feature schemas do not match."
)

assert not Xtrain.isna().any().any(), "Missing values in Xtrain."
assert not Xtest.isna().any().any(), "Missing values in Xtest."

assert set(ytrain.unique()) == {0, 1}
assert set(ytest.unique()) == {0, 1}

# <<< FIN COMPLEMENT


numeric_features = [
    "Age",
    "CityTier",
    "DurationOfPitch",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "PreferredPropertyStar",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "MonthlyIncome"
]   # complete the code to list all numerical feature names (same as in prep.py)

categorical_features = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "ProductPitched",
    "MaritalStatus",
    "Designation"
]   # complete the code to list all categorical feature names (same as in prep.py)

# >>> COMPLEMENT
# Validate the training and test feature schemas.

assert set(numeric_features + categorical_features) == set(Xtrain.columns), (
    "Feature mismatch: check prep.py and the training dataset."
)

assert len(numeric_features) == 12
assert len(categorical_features) == 6

print("\nTRAINING DATA")
print("Training observations:", len(Xtrain))
print("Test observations:", len(Xtest))
print("Predictive features:", Xtrain.shape[1])
print("Numerical features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

# <<< FIN COMPLEMENT


# Set the class weight to handle class imbalance
class_weight = (
    ytrain.value_counts()[0] / ytrain.value_counts()[1]
)

# Define the preprocessing steps
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown='ignore'), categorical_features)
)

# Define base XGBoost model
# >>> COMPLEMENT
# Set reproducibility and prevent excessive parallel processing.
xgb_model = xgb.XGBClassifier(
    scale_pos_weight=float(class_weight),
    random_state=42,
    eval_metric="logloss",
    n_jobs=1
)
# <<< FIN COMPLEMENT


# Define hyperparameter grid
# Fill in suitable values for each parameter based on your understanding of XGBoost tuning.
param_grid = {
    'xgbclassifier__n_estimators': [100, 200],        # Number of boosting trees. More trees can improve performance but increase training time.
    'xgbclassifier__max_depth': [3, 5],           # Maximum depth of each tree. Higher values increase model complexity and risk of overfitting.
    'xgbclassifier__colsample_bytree': [0.8, 1.0],    # Fraction of features sampled when building each tree.
    'xgbclassifier__colsample_bylevel': [0.8, 1.0],   # Fraction of features sampled at each tree level.
    'xgbclassifier__learning_rate': [0.05, 0.1],       # Step size used during boosting. Smaller values may improve generalization but require more trees.
    'xgbclassifier__reg_lambda': [1, 5],          # L2 regularization strength. Higher values help reduce overfitting.
}

# Model pipeline
model_pipeline = make_pipeline(preprocessor, xgb_model)   # complete the code to build the model pipeline by chaining preprocessor and xgb_model

# >>> COMPLEMENT
# Use stratified cross-validation and optimize F1 for the buyer class.

cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Use the same classification threshold as the Streamlit application.
classification_threshold = 0.45

# Evaluate F1 using predicted probabilities and the selected threshold.
def f1_at_threshold(estimator, X, y_true):
    probabilities = estimator.predict_proba(X)[:, 1]
    predictions = (
        probabilities >= classification_threshold
    ).astype(int)

    return f1_score(
        y_true,
        predictions,
        zero_division=0
    )

# <<< FIN COMPLEMENT

# Start MLflow run
with mlflow.start_run(run_name="Tourism_Model_Building"):

    # Hyperparameter tuning with GridSearchCV

    # >>> COMPLEMENT
    # F1 is used instead of accuracy to account for class imbalance.
    grid_search = GridSearchCV(
        model_pipeline,
        param_grid,
        cv=cv_strategy,
        scoring=f1_at_threshold,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
        error_score="raise"
    )
    # <<< FIN COMPLEMENT

    grid_search.fit(Xtrain, ytrain)

    # Log every parameter combination tried during the search as a nested run,
    # so all experiments can be compared side by side in the MLflow UI
    results = grid_search.cv_results_

    for i in range(len(results["params"])):
        with mlflow.start_run(nested=True):
            mlflow.log_params(results["params"][i])
            mlflow.log_metric(
                "mean_test_f1",
                results["mean_test_score"][i]
            )
            mlflow.log_metric(
                "std_test_f1",
                results["std_test_score"][i]
            )

            # >>> COMPLEMENT
            # Record training F1 to help identify overfitting.
            mlflow.log_metric(
                "mean_train_f1",
                results["mean_train_score"][i]
            )
            # <<< FIN COMPLEMENT


    # Log the best hyperparameters in the main run
    mlflow.log_params(grid_search.best_params_)

    # Store the best model
    best_model = grid_search.best_estimator_

    # >>> COMPLEMENT
    # Record cross-validation performance.
    mlflow.log_metric(
        "best_cv_f1",
        grid_search.best_score_
    )

    print("\nBEST MODEL PARAMETERS")
    print(grid_search.best_params_)
    print("Best cross-validation F1:", round(grid_search.best_score_, 4))

    # <<< FIN COMPLEMENT


    # Set classification threshold
    # CORRECTION: use 0.45 to match the Streamlit application.
    classification_threshold = 0.45

    # Make predictions on the training and test data
    y_pred_train_proba = best_model.predict_proba(Xtrain)[:, 1]
    y_pred_train = (
        y_pred_train_proba >= classification_threshold
    ).astype(int)

    y_pred_test_proba = best_model.predict_proba(Xtest)[:, 1]
    y_pred_test = (
        y_pred_test_proba >= classification_threshold
    ).astype(int)


    # Evaluation
    train_report = classification_report(
        ytrain,
        y_pred_train,
        output_dict=True,
        zero_division=0
    )

    test_report = classification_report(
        ytest,
        y_pred_test,
        output_dict=True,
        zero_division=0
    )

    # >>> COMPLEMENT
    # Calculate additional classification metrics.

    train_metrics = {
        "accuracy": accuracy_score(ytrain, y_pred_train),
        "precision": precision_score(ytrain, y_pred_train, zero_division=0),
        "recall": recall_score(ytrain, y_pred_train, zero_division=0),
        "f1": f1_score(ytrain, y_pred_train, zero_division=0),
        "roc_auc": roc_auc_score(ytrain, y_pred_train_proba),
        "pr_auc": average_precision_score(ytrain, y_pred_train_proba)
    }

    test_metrics = {
        "accuracy": accuracy_score(ytest, y_pred_test),
        "precision": precision_score(ytest, y_pred_test, zero_division=0),
        "recall": recall_score(ytest, y_pred_test, zero_division=0),
        "f1": f1_score(ytest, y_pred_test, zero_division=0),
        "roc_auc": roc_auc_score(ytest, y_pred_test_proba),
        "pr_auc": average_precision_score(ytest, y_pred_test_proba)
    }

    print("\nTRAINING METRICS")
    for name, value in train_metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nTEST METRICS")
    for name, value in test_metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nTEST CLASSIFICATION REPORT")
    print(classification_report(
        ytest,
        y_pred_test,
        zero_division=0
    ))

    print("\nTEST CONFUSION MATRIX")
    print(confusion_matrix(ytest, y_pred_test))

    # <<< FIN COMPLEMENT


    # Log metrics
    # CORRECTION: use consistent metric names and include ROC-AUC and PR-AUC.
    mlflow.log_metrics({
        "train_accuracy": train_metrics["accuracy"],
        "train_precision": train_metrics["precision"],
        "train_recall": train_metrics["recall"],
        "train_f1": train_metrics["f1"],
        "train_roc_auc": train_metrics["roc_auc"],
        "train_pr_auc": train_metrics["pr_auc"],

        "test_accuracy": test_metrics["accuracy"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_f1": test_metrics["f1"],
        "test_roc_auc": test_metrics["roc_auc"],
        "test_pr_auc": test_metrics["pr_auc"],

        "classification_threshold": classification_threshold
    })


    # Save the model next to app.py so the Streamlit app can load it directly,
    # and log it as an MLflow artifact for traceability

    # CORRECTION: retain model.pkl because app.py loads model.pkl.
    model_path = str(DEPLOYMENT_DIR / "model.pkl")

    joblib.dump(best_model, model_path)

    mlflow.log_artifact(model_path, artifact_path="model")

    print(f"\nModel saved to {model_path}")

    # >>> COMPLEMENT
    # Save a model evaluation report for audit and reproducibility.

    evaluation_report = {
        "model": "XGBoost",
        "selection_metric": "F1",
        "cross_validation_folds": 5,
        "classification_threshold": classification_threshold,
        "best_parameters": grid_search.best_params_,
        "best_cv_f1": float(grid_search.best_score_),
        "training_metrics": train_metrics,
        "testing_metrics": test_metrics,
        "training_observations": len(Xtrain),
        "testing_observations": len(Xtest),
        "predictive_features": Xtrain.shape[1]
    }

    evaluation_path = REPORT_DIR / "model_evaluation_report.json"

    with open(evaluation_path, "w", encoding="utf-8") as file:
        json.dump(evaluation_report, file, indent=4)

    mlflow.log_artifact(
        str(evaluation_path),
        artifact_path="reports"
    )

    print("Evaluation report saved:", evaluation_path)

    print("\nMODEL BUILDING: SUCCESS")

    # <<< FIN COMPLEMENT
