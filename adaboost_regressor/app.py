import streamlit as st
import pickle
import numpy as np

# LOAD MODEL

with open("models/adaboost_regressor.pkl", "rb") as f:
    model = pickle.load(f)

# PAGE TITLE

st.title("California Housing Prediction")

st.write("AdaBoost Regressor")

# HYPERPARAMETERS

st.subheader("Model Hyperparameters")

st.write("Base Estimator: Decision Tree")

st.write("Number of Estimators: 100")

st.write("Learning Rate: 0.1")

# USER INPUTS

MedInc = st.slider("Median Income", 0.0, 20.0, 5.0)

HouseAge = st.slider("House Age", 1.0, 60.0, 20.0)

AveRooms = st.slider("Average Rooms", 1.0, 20.0, 5.0)

AveBedrms = st.slider("Average Bedrooms", 1.0, 10.0, 2.0)

Population = st.slider("Population", 1.0, 50000.0, 1000.0)

AveOccup = st.slider("Average Occupancy", 1.0, 10.0, 3.0)

Latitude = st.slider("Latitude", 32.0, 42.0, 37.0)

Longitude = st.slider("Longitude", -125.0, -113.0, -120.0)

# PREDICTION

if st.button("Predict House Price"):
    input_data = np.array(
        [
            [
                MedInc,
                HouseAge,
                AveRooms,
                AveBedrms,
                Population,
                AveOccup,
                Latitude,
                Longitude,
            ]
        ]
    )

    prediction = model.predict(input_data)

    st.success(f"Predicted House Price: ${prediction[0] * 100000:,.2f}")
