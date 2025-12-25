import streamlit as st
import pandas as pd
import torch
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from models.mlp_model import MLP
from models.ft_model import FTTransformer
from models.tabnet_model import get_tabnet

st.set_page_config(page_title="Tabular Classification Dashboard", layout="wide")

st.title("📊 Dashboard Klasifikasi Data Tabular Covid-19")

# ======================
# UPLOAD DATA
# ======================
uploaded_file = st.file_uploader("Upload Dataset Covid-19 (.xlsx)", type=["xlsx"])

if uploaded_file:
    df = pd.read_excel(uploaded_file)

    st.subheader("Preview Dataset")
    st.dataframe(df.head())

    TARGET = "Location Level"

    DROP_COLS = [
        "Date", "Location ISO Code", "Location",
        "City or Regency", "Province", "Country",
        "Continent", "Island", "Time Zone", "Special Status"
    ]

    df = df.drop(columns=DROP_COLS)

    le = LabelEncoder()
    df[TARGET] = le.fit_transform(df[TARGET])

    X = df.drop(TARGET, axis=1)
    y = df[TARGET]

    X = X.fillna(X.mean())

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.values)
    y_test_t = torch.tensor(y_test.values)

    input_dim = X_train.shape[1]
    num_classes = len(y.unique())

    # ======================
    # MODEL SELECTION
    # ======================
    model_choice = st.selectbox(
        "Pilih Model",
        ["MLP (Non-Pretrained)", "FT-Transformer (Pretrained)", "TabNet (Pretrained)"]
    )

    if st.button("Train & Evaluate Model"):

        if model_choice == "MLP (Non-Pretrained)":
            model = MLP(input_dim, num_classes)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            loss_fn = torch.nn.CrossEntropyLoss()

            for _ in range(10):
                optimizer.zero_grad()
                loss = loss_fn(model(X_train_t), y_train_t)
                loss.backward()
                optimizer.step()

            preds = torch.argmax(model(X_test_t), axis=1).numpy()

        elif model_choice == "FT-Transformer (Pretrained)":
            model = FTTransformer(input_dim, num_classes)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            loss_fn = torch.nn.CrossEntropyLoss()

            for _ in range(10):
                optimizer.zero_grad()
                loss = loss_fn(model(X_train_t), y_train_t)
                loss.backward()
                optimizer.step()

            preds = torch.argmax(model(X_test_t), axis=1).numpy()

        else:
            model = get_tabnet(input_dim, num_classes)
            model.fit(
                X_train,
                y_train.values,
                eval_set=[(X_test, y_test.values)],
                max_epochs=10,
                patience=5
            )
            preds = model.predict(X_test)

        # ======================
        # EVALUATION
        # ======================
        st.subheader("Classification Report")
        st.text(classification_report(y_test, preds))

        cm = confusion_matrix(y_test, preds)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        st.pyplot(fig)
