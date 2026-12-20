import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------- Load the trained model ----------
@st.cache_resource
def load_model():
    model = joblib.load("models/rent_model.joblib")
    columns = joblib.load("models/feature_columns.joblib")
    return model, columns

model, columns = load_model()

CITIES = ["amsterdam", "rotterdam", "den-haag", "utrecht", "eindhoven", "delft",
          "groningen", "enschede", "tilburg", "nijmegen", "maastricht", "wageningen",
          "arnhem", "almere", "leeuwarden", "other"]

KEYWORDS = {
    "has_balcony": "balcon|balkon",
    "has_garden": "garden|tuin",
    "has_washing_machine": "washing machine|wasmachine",
    "has_parking": "parking|parkeer",
    "is_short_stay": "short stay|short-term|temporary|tijdelijk",
    "is_luxury": "luxur|renovated|brand new|new build",
}


def make_features(listing):
    """Turn the form inputs into one row with exactly the model's columns."""
    row = dict.fromkeys(columns, 0)
    row["size"] = listing["size"]
    row["n_roommates"] = listing["n_roommates"]
    row["price_includes_utilities"] = int(listing["utilities_included"])
    row["has_internet"] = int(listing["internet"])

    # One-hot columns, e.g. city="delft" -> city_delft = 1
    for prefix in ["place_type", "furnish_type", "city", "kitchen", "bathroom", "toilet", "living_room"]:
        row[f"{prefix}_{listing[prefix]}"] = 1
    row[f"energy_{listing['energy']}"] = 1

    # Simple text features from the description
    desc = listing["description"].lower()
    for name, pattern in KEYWORDS.items():
        row[name] = int(pd.Series([desc]).str.contains(pattern).iloc[0])
    row["description_length"] = len(desc)

    return pd.DataFrame([row])[columns]


# ---------- Page ----------
st.set_page_config(page_title="Rent Radar NL", page_icon="🏠")
st.title("🏠 Rent Radar NL")
st.write("Is this rent fair? Enter a listing and the model estimates what it *should* cost, "
         "based on 1,700 Kamernet listings from July 2025.")

col1, col2 = st.columns(2)
with col1:
    price = st.number_input("Asking rent (€ per month)", 100, 5000, 700, step=10)
    size = st.number_input("Size (m²)", 5, 200, 16)
    city = st.selectbox("City", CITIES, format_func=lambda c: c.replace("-", " ").title())
    place_type = st.selectbox("Type", ["room", "studio", "apartment"])
    furnish_type = st.selectbox("Furnishing", ["furnished", "unfurnished", "uncarpeted"])
    n_roommates = st.slider("Number of roommates", 0, 8, 2)
with col2:
    kitchen = st.selectbox("Kitchen", ["shared", "private", "no"])
    bathroom = st.selectbox("Bathroom", ["shared", "private", "no"])
    toilet = st.selectbox("Toilet", ["shared", "private"])
    living_room = st.selectbox("Living room", ["shared", "private", "no"])
    energy = st.selectbox("Energy label", ["nan", "a", "b", "c", "d", "e", "f", "g"],
                          format_func=lambda e: "Unknown" if e == "nan" else e.upper())
    utilities_included = st.checkbox("Utilities included in rent", value=True)
    internet = st.checkbox("Internet included", value=True)

description = st.text_area("Listing description (optional, paste the ad text)", height=120)

if st.button("Check this rent", type="primary"):
    listing = dict(size=size, n_roommates=n_roommates, utilities_included=utilities_included,
                   internet=internet, place_type=place_type, furnish_type=furnish_type,
                   city=city, kitchen=kitchen, bathroom=bathroom, toilet=toilet,
                   living_room=living_room, energy=energy, description=description)
    fair_price = float(model.predict(make_features(listing))[0])
    diff_pct = (price - fair_price) / fair_price * 100

    st.metric("Estimated fair rent", f"€{fair_price:,.0f}",
              delta=f"{diff_pct:+.0f}% asking vs fair", delta_color="inverse")

    if diff_pct > 15:
        st.error(f"🚩 Overpriced: about €{price - fair_price:,.0f} more than similar listings.")
    elif diff_pct < -15:
        st.success(f"✅ Good deal: about €{fair_price - price:,.0f} below similar listings.")
    else:
        st.info("👍 Fair: in line with similar listings.")

    st.caption("Estimate from a machine learning model (average error ≈ €180). "
               "Not legal advice: check the official maximum rent with the Huurcommissie.")