import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- CONFIG ----------------
st.set_page_config(page_title="🚗 Car Price AI", layout="wide")

# ---------------- THEME (CLEAN + READABLE DARK UI) ----------------
st.markdown("""
<style>

/* Background */
.stApp {
    background-color: #0f172a;
    color: #f1f5f9;
}

/* Headings */
h1, h2, h3 {
    color: #38bdf8 !important;
}

/* Text */
p, label {
    color: #e2e8f0 !important;
}

/* Buttons */
.stButton>button {
    background: linear-gradient(90deg, #38bdf8, #22c55e);
    color: black;
    font-weight: bold;
    border-radius: 10px;
    padding: 10px 18px;
}

.stButton>button:hover {
    transform: scale(1.05);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111827;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
model = joblib.load("models/car_price_model.pkl")

# ---------------- LOAD DATA ----------------
df = pd.read_csv("data/car data.csv")

st.title("🚗 AI Car Price Prediction Dashboard")

st.write("Predict car price using Machine Learning + explore insights 📊")

# ---------------- INPUT UI ----------------
col1, col2 = st.columns(2)

with col1:
    present_price = st.slider("Present Price (Lakhs)", 0.0, 50.0, 5.0)
    kms_driven = st.number_input("KMs Driven", 0, 200000, 30000)
    owner = st.selectbox("Owner", [0, 1, 2, 3])

with col2:
    year = st.slider("Year", 1990, 2026, 2015)
    fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
    seller_type = st.selectbox("Seller Type", ["Dealer", "Individual"])
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])

# ---------------- FEATURE ENGINEERING ----------------
car_age = 2026 - year

# ---------------- PREDICTION ----------------
if st.button("🚀 Predict Price"):

    input_df = pd.DataFrame([{
        "Present_Price": present_price,
        "Kms_Driven": kms_driven,
        "Owner": owner,
        "Car_Age": car_age,
        "Fuel_Type": fuel_type,
        "Seller_Type": seller_type,
        "Transmission": transmission
    }])

    prediction = model.predict(input_df)[0]

    st.success(f"💰 Predicted Price: ₹ {prediction:.2f} Lakhs")

# ---------------- GRAPHS ----------------
st.markdown("---")
st.subheader("📊 Data Insights Dashboard")

col3, col4 = st.columns(2)

with col3:
    st.write("📉 Price Distribution")
    fig1, ax1 = plt.subplots()
    sns.histplot(df["Selling_Price"], kde=True, ax=ax1, color="#38bdf8")
    ax1.set_facecolor("#f8fafc")
    fig1.patch.set_facecolor("#f8fafc")
    st.pyplot(fig1)

with col4:
    st.write("📈 Year vs Price")
    fig2, ax2 = plt.subplots()
    sns.scatterplot(x=df["Year"], y=df["Selling_Price"], ax=ax2, color="#22c55e")
    ax2.set_facecolor("#f8fafc")
    fig2.patch.set_facecolor("#f8fafc")
    st.pyplot(fig2)

col5, col6 = st.columns(2)

with col5:
    st.write("⛽ Fuel Type Impact")
    fig3, ax3 = plt.subplots()
    sns.boxplot(x=df["Fuel_Type"], y=df["Selling_Price"], ax=ax3, palette="Set2")
    ax3.set_facecolor("#f8fafc")
    fig3.patch.set_facecolor("#f8fafc")
    st.pyplot(fig3)

with col6:
    st.write("⚙️ Transmission Impact")
    fig4, ax4 = plt.subplots()
    sns.boxplot(x=df["Transmission"], y=df["Selling_Price"], ax=ax4, palette="Set3")
    ax4.set_facecolor("#f8fafc")
    fig4.patch.set_facecolor("#f8fafc")
    st.pyplot(fig4)