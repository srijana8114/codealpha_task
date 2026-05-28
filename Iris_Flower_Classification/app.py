import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- PAGE SETUP ----------------
st.set_page_config(page_title="Iris Dashboard", layout="wide")

st.title("🌸 Iris Flower Classification Dashboard")

# ---------------- LOAD DATA ----------------
df = pd.read_csv("data/iris.csv")

# ---------------- LOAD MODEL ----------------
model = joblib.load("models/model.pkl")

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs(["📊 Dataset", "📈 Graphs", "🤖 Prediction"])

# ================= TAB 1 =================
with tab1:
    st.subheader("📄 Dataset Preview")
    st.dataframe(df)

    st.subheader("📌 Dataset Info")
    st.write("Shape:", df.shape)
    st.write(df.describe())

    st.subheader("📊 Species Count")
    st.bar_chart(df["Species"].value_counts())

# ================= TAB 2 =================
with tab2:
    st.subheader("📊 Visual Analysis")

    # 1. Countplot
    fig1, ax1 = plt.subplots()
    sns.countplot(x="Species", data=df, ax=ax1)
    st.pyplot(fig1)

    # 2. Scatter plot
    fig2, ax2 = plt.subplots()
    sns.scatterplot(
        x="SepalLengthCm",
        y="PetalLengthCm",
        hue="Species",
        data=df,
        ax=ax2
    )
    st.pyplot(fig2)

    # 3. HEATMAP FIXED 🔥
    fig3, ax3 = plt.subplots()

    numeric_df = df.select_dtypes(include="number")  # ONLY numeric columns
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", ax=ax3)

    st.pyplot(fig3)

# ================= TAB 3 =================
with tab3:
    st.subheader("🤖 Predict Iris Species")

    sepal_length = st.slider("Sepal Length", 4.0, 8.0)
    sepal_width = st.slider("Sepal Width", 2.0, 4.5)
    petal_length = st.slider("Petal Length", 1.0, 7.0)
    petal_width = st.slider("Petal Width", 0.1, 2.5)

    input_data = pd.DataFrame([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]], columns=[
        "SepalLengthCm",
        "SepalWidthCm",
        "PetalLengthCm",
        "PetalWidthCm"
    ])

    if st.button("Predict"):
        prediction = model.predict(input_data)
        st.success(f"🌸 Predicted Species: {prediction[0]}")