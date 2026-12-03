import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

# ── Page settings ─────────────────────────────────────────────
st.set_page_config(page_title="Delivery Time Predictor", page_icon="🛵")

# ── Load the saved model and preprocessing info ───────────────
MODELS_DIR = Path(__file__).parent / "models"


@st.cache_resource
def load_files():
    model = joblib.load(MODELS_DIR / "delivery_model.pkl")
    prep = joblib.load(MODELS_DIR / "preprocessing.pkl")
    return model, prep


model, prep = load_files()
options = prep["category_options"]   # Choices for the dropdowns

# ── Title ─────────────────────────────────────────────────────
st.title("🛵 Food Delivery Time Predictor")
st.write("Enter the order details below, then click **Predict** to estimate the delivery time.")

# ── Input form ────────────────────────────────────────────────
with st.form("order_form"):
    st.subheader("📦 Order")
    col1, col2 = st.columns(2)
    with col1:
        distance_km = st.number_input("Distance (km)", min_value=0.1, max_value=50.0, value=5.0, step=0.5)
        preparation_time_min = st.number_input("Preparation Time (min)", min_value=1, max_value=90, value=20)
        restaurant_active_orders = st.number_input("Restaurant Active Orders", min_value=0, max_value=30, value=8)
    with col2:
        order_size = st.selectbox("Order Size", options["order_size"], index=options["order_size"].index("Medium"))
        cuisine_type = st.selectbox("Cuisine Type", options["cuisine_type"])
        is_batched_order = st.selectbox("Batched Order?", options["is_batched_order"])

    st.subheader("🌦️ Conditions")
    col3, col4 = st.columns(2)
    with col3:
        traffic_level = st.selectbox("Traffic Level", ["Low", "Medium", "High", "Very High"], index=1)
        weather_condition = st.selectbox("Weather", options["weather_condition"])
    with col4:
        time_of_day = st.selectbox("Time of Day", ["Morning", "Afternoon", "Evening", "Night"])
        day_type = st.selectbox("Day Type", options["day_type"])

    st.subheader("🧑 Courier")
    col5, col6 = st.columns(2)
    with col5:
        vehicle_type = st.selectbox("Vehicle Type", options["vehicle_type"], index=options["vehicle_type"].index("Motorcycle"))
        courier_experience_years = st.number_input("Experience (years)", min_value=0.0, max_value=15.0, value=3.0, step=0.5)
    with col6:
        courier_rating = st.slider("Courier Rating", min_value=1.0, max_value=5.0, value=4.5, step=0.1)

    submitted = st.form_submit_button("🔮 Predict Delivery Time", use_container_width=True)

# ── Prediction ────────────────────────────────────────────────
if submitted:
    # 1) Put the inputs in a table (same columns as the training data)
    new_order = pd.DataFrame([{
        "distance_km": distance_km,
        "traffic_level": traffic_level,
        "weather_condition": weather_condition,
        "time_of_day": time_of_day,
        "day_type": day_type,
        "vehicle_type": vehicle_type,
        "preparation_time_min": preparation_time_min,
        "courier_experience_years": courier_experience_years,
        "courier_rating": courier_rating,
        "order_size": order_size,
        "cuisine_type": cuisine_type,
        "restaurant_active_orders": restaurant_active_orders,
        "is_batched_order": is_batched_order,
    }])

    # 2) Same preprocessing as training: one-hot encode, then match the model's columns
    new_order_encoded = pd.get_dummies(new_order, dtype=int)
    new_order_encoded = new_order_encoded.reindex(columns=prep["model_columns"], fill_value=0)

    # 3) Predict
    prediction = model.predict(new_order_encoded)[0]
    prediction = max(prediction, 0)   # A delivery time can't be negative

    st.success(f"### ⏱️ Estimated Delivery Time: {prediction:.0f} minutes")

    with st.expander("See the order details"):
        st.dataframe(new_order.T.astype(str).rename(columns={0: "Value"}))
