
import streamlit as st
import pandas as pd
import joblib

# Load trained ML pipeline
model = joblib.load("car_price_model.pkl(1)")

# Page configuration
st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="centered"
)

st.title("Used Car Price Prediction")
st.write("Predict the estimated selling price of a used car using Machine Learning.")

st.divider()

st.subheader("Enter Car Details")

col1, col2 = st.columns(2)

with col1:
    brand = st.text_input("Car Brand", placeholder="e.g. Maruti")
    year = st.number_input(
        "Manufacturing Year",
        min_value=1980,
        max_value=2026,
        value=2018
    )
    km_driven = st.number_input(
        "Kilometres Driven",
        min_value=0,
        value=50000
    )
    fuel = st.selectbox(
        "Fuel Type",
        ["Petrol", "Diesel", "CNG", "LPG", "Electric"]
    )

with col2:
    seller_type = st.selectbox(
        "Seller Type",
        ["Individual", "Dealer", "Trustmark Dealer"]
    )
    transmission = st.selectbox(
        "Transmission",
        ["Manual", "Automatic"]
    )
    owner = st.selectbox(
        "Previous Ownership",
        [
            "First Owner",
            "Second Owner",
            "Third Owner",
            "Fourth & Above Owner",
            "Test Drive Car"
        ]
    )

st.divider()

if st.button("Predict Selling Price", type="primary"):

    if not brand.strip():
        st.error("Please enter a car brand.")

    else:
        input_data = pd.DataFrame({
            "year": [year],
            "km_driven": [km_driven],
            "brand": [brand.strip()],
            "fuel": [fuel],
            "seller_type": [seller_type],
            "transmission": [transmission],
            "owner": [owner]
        })

        try:
            prediction = model.predict(input_data)[0]

            if prediction < 0:
                st.warning("The model generated a negative price estimate. Please check the input.")
            else:
                st.success("Prediction generated successfully!")

                st.metric(
                    label="Estimated Selling Price",
                    value=f"₹{prediction:,.0f}"
                )

                st.caption(
                    "This is an ML-generated estimate and not a guaranteed market price."
                )

        except Exception as e:
            st.error(f"Prediction error: {e}")
