import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# Page setup
st.set_page_config(
    page_title="Banknote Authentication",
    page_icon="💵",
    layout="centered"
)

st.title("💵 Banknote Authentication using KNN")
st.write(
    "Enter the four image measurements of a banknote to check "
    "whether it is genuine or forged."
)

# Dataset column names
COLUMNS = ["variance", "skewness", "curtosis", "entropy", "class"]

# Load the dataset
@st.cache_data
def load_data():
    return pd.read_csv(
        "/Users/cmvishnu/Desktop/Innomatics/ML/datasets/data_banknote_authentication.txt",
        header=None,
        names=COLUMNS
    )

try:
    df = load_data()

    # Separate input features and target
    X = df.drop("class", axis=1).values
    y = df["class"].values

    # Select the number of neighbours
    k = st.sidebar.select_slider(
        "K (number of neighbours)",
        options=[1, 3, 5, 7, 9, 11],
        value=5
    )

    # Scale the data and train the KNN model
    @st.cache_resource
    def train_model(k):
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_scaled, y)

        return scaler, model

    scaler, model = train_model(k)

    st.subheader("Enter Banknote Measurements")

    col1, col2 = st.columns(2)

    variance = col1.number_input(
        "Variance",
        value=float(round(df["variance"].mean(), 2))
    )
    skewness = col2.number_input(
        "Skewness",
        value=float(round(df["skewness"].mean(), 2))
    )
    curtosis = col1.number_input(
        "Curtosis",
        value=float(round(df["curtosis"].mean(), 2))
    )
    entropy = col2.number_input(
        "Entropy",
        value=float(round(df["entropy"].mean(), 2))
    )

    if st.button("Predict", type="primary", use_container_width=True):
        new_note = np.array([[variance, skewness, curtosis, entropy]])
        new_note_scaled = scaler.transform(new_note)

        prediction = model.predict(new_note_scaled)[0]
        probabilities = model.predict_proba(new_note_scaled)[0]

        if prediction == 0:
            st.success("Prediction: Genuine banknote")
        else:
            st.error("Prediction: Forged banknote")

        st.write(f"Selected K value: **{k}**")
        st.write(
            f"Model confidence (probability for predicted class): "
            f"**{probabilities[prediction] * 100:.2f}%**"
        )

    with st.expander("View dataset details"):
        st.write("Dataset preview")
        st.dataframe(df.head())
        st.write(f"Total rows: {df.shape[0]}")
        st.write(f"Total columns: {df.shape[1]}")
        st.write("Class distribution (0 = Genuine, 1 = Forged)")
        st.bar_chart(df["class"].value_counts().sort_index())

except FileNotFoundError:
    st.error(
        "Dataset file not found. Place "
        "'data_banknote_authentication.txt' in the same folder as app.py."
    )
except Exception as e:
    st.error(f"Something went wrong: {e}")
