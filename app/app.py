import joblib
import pandas as pd
import streamlit as st

from src.config import MODELS_DIR
from src.features import add_engineered_features

st.title("Prediksi Keterlambatan Pengiriman")
st.write("Isi detail pengiriman di bawah:")

# load model yang udah ditraining & disimpen di tahap sebelumnya
model = joblib.load(MODELS_DIR / "tuned_model.pkl")

# form input, opsinya diambil dari kategori yang ada di dataset
delivery_partner = st.selectbox("Delivery Partner", ["delhivery", "xpressbees", "ekart", "shadowfax", "amazon logistics", "blue dart", "ecom express", "dhl", "fedex"])
package_type = st.selectbox("Package Type", ["pharmacy", "groceries", "electronics", "documents", "cosmetics", "fragile items", "automobile parts", "clothing", "furniture"])
vehicle_type = st.selectbox("Vehicle Type", ["truck", "bike", "van", "ev van", "ev bike", "scooter"])
delivery_mode = st.selectbox("Delivery Mode", ["express", "same day", "two day", "standard"])
region = st.selectbox("Region", ["central", "west", "south", "north", "east"])
weather_condition = st.selectbox("Weather Condition", ["stormy", "rainy", "foggy", "clear", "hot", "cold"])
distance_km = st.slider("Distance (km)", 0.0, 300.0, 100.0)
package_weight_kg = st.slider("Package Weight (kg)", 0.0, 50.0, 20.0)

if st.button("Prediksi"):
    # susun input jadi 1 baris dataframe, nama kolomnya harus sama kaya pas training
    input_data = pd.DataFrame([{
        "delivery_partner": delivery_partner,
        "package_type": package_type,
        "vehicle_type": vehicle_type,
        "delivery_mode": delivery_mode,
        "region": region,
        "weather_condition": weather_condition,
        "distance_km": distance_km,
        "package_weight_kg": package_weight_kg,
    }])

    # Pastikan fitur category baru (distance_category) ikut ditambahkan
    input_data = add_engineered_features(input_data)
    st.write(f"Kategori jarak: **{input_data['distance_category'].iloc[0]}**")

    pred = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0][1]

    if pred == 1:
        st.error(f"Diprediksi DELAYED (kemungkinan {proba:.1%})")
    else:
        st.success(f"Diprediksi ON TIME (kemungkinan delayed cuma {proba:.1%})")