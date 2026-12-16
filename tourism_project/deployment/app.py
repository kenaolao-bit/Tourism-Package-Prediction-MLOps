
import os
import streamlit as st
import pandas as pd
import joblib

# >>> COMPLEMENT
# Additional library for robust path management.
from pathlib import Path

# Define the model path and classification threshold.
MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"
CLASSIFICATION_THRESHOLD = 0.45

# Verify that the trained model exists before loading it.
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )
# <<< FIN COMPLEMENT


# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")   # complete the code: filename of the trained model saved by train.py (must match the filename you used there)
model = joblib.load(model_path)

# >>> COMPLEMENT
# Extract the categories learned during model training.
# This guarantees consistency between training and prediction.

preprocessor = model.named_steps["columntransformer"]
encoder = preprocessor.named_transformers_["onehotencoder"]

categorical_feature_names = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "ProductPitched",
    "MaritalStatus",
    "Designation"
]

category_options = dict(
    zip(categorical_feature_names, encoder.categories_)
)

# <<< FIN COMPLEMENT


# Streamlit UI for Tourism Package Prediction
st.title("Tourism Package Prediction")
st.write("Fill the customer details below to predict if they'll purchase a travel package")

# Collect user input
Age = st.slider("Age", 18, 70, 30)
TypeofContact = st.selectbox("Type of Contact", category_options["TypeofContact"])
CityTier = st.selectbox("City Tier", [1, 2, 3])
DurationOfPitch = st.slider("Duration of Pitch (mins)", 0, 100, 15)
Occupation = st.selectbox("Occupation", category_options["Occupation"])
Gender = st.selectbox("Gender", category_options["Gender"])
NumberOfPersonVisiting = st.slider("Number of Persons Visiting", 1, 5, 2)
NumberOfFollowups = st.slider("Number of Follow-ups", 1, 10, 3)
ProductPitched = st.selectbox("Product Pitched", category_options["ProductPitched"])
PreferredPropertyStar = st.selectbox("Preferred Property Star", [1, 2, 3, 4, 5])
MaritalStatus = st.selectbox("Marital Status", category_options["MaritalStatus"])
NumberOfTrips = st.slider("Number of Trips", 1, 20, 3)
Passport = st.selectbox("Has Passport?", ["Yes", "No"])
PitchSatisfactionScore = st.slider("Pitch Satisfaction Score", 1, 5, 3)
OwnCar = st.selectbox("Owns a Car?", ["Yes", "No"])
NumberOfChildrenVisiting = st.slider("Number of Children Visited", 0, 5, 1)
Designation = st.selectbox("Designation", category_options["Designation"])
MonthlyIncome = st.number_input("Monthly Income", min_value=1000.0, value=30000.0)

# ----------------------------
# Prepare input data
# ----------------------------
input_data = pd.DataFrame([{
    'Age': Age,
    'TypeofContact': TypeofContact,
    'CityTier': CityTier,
    'DurationOfPitch': DurationOfPitch,
    'Occupation': Occupation,
    'Gender': Gender,
    'NumberOfPersonVisiting': NumberOfPersonVisiting,
    'NumberOfFollowups': NumberOfFollowups,
    'ProductPitched': ProductPitched,
    'PreferredPropertyStar': PreferredPropertyStar,
    'MaritalStatus': MaritalStatus,
    'NumberOfTrips': NumberOfTrips,
    'Passport': 1 if Passport == "Yes" else 0,
    'PitchSatisfactionScore': PitchSatisfactionScore,
    'OwnCar': 1 if OwnCar == "Yes" else 0,
    'NumberOfChildrenVisiting': NumberOfChildrenVisiting,
    'Designation': Designation,
    'MonthlyIncome': MonthlyIncome
}])

# >>> COMPLEMENT
# Verify that the application input schema matches model expectations.
expected_features = list(
    model.named_steps["columntransformer"].feature_names_in_
)

assert list(input_data.columns) == expected_features, (
    "Application input features do not match the trained model."
)
# <<< FIN COMPLEMENT

# Set the classification threshold
classification_threshold = CLASSIFICATION_THRESHOLD

# Predict button
if st.button("Predict"):
    prob = model.predict_proba(input_data)[0,1]
    pred = int(prob >= classification_threshold)
    result = "will purchase the travel package" if pred == 1 else "is unlikely to purchase"
    st.write(f"Prediction: Customer {result}")

    # >>> COMPLEMENT
    # Display the predicted purchase probability.
    st.metric(
        "Probability of purchasing the package",
        f"{prob:.2%}"
    )

    st.caption(
        f"Classification threshold: {classification_threshold:.0%}"
    )

    # <<< FIN COMPLEMENT
