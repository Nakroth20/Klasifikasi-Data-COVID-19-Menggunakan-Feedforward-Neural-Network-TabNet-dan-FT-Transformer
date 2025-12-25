import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from models.mlp_model import MLP
from models.ft_model import FTTransformer
from models.tabnet_model import get_tabnet
from utils.evaluation import evaluate

# ======================
# LOAD DATA
# ======================
print("Loading dataset...")
df = pd.read_excel("data/Covid-19.xlsx")

TARGET = "Location Level"

DROP_COLS = [
    "Date", "Location ISO Code", "Location",
    "City or Regency", "Province", "Country",
    "Continent", "Island", "Time Zone", "Special Status"
]

df = df.drop(columns=DROP_COLS)

# Encode target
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

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train.values)
y_test = torch.tensor(y_test.values)

input_dim = X_train.shape[1]
num_classes = len(y.unique())

# ======================
# 1️⃣ MLP MODEL
# ======================
mlp = MLP(input_dim, num_classes)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(mlp.parameters(), lr=0.001)

for epoch in range(10):
    optimizer.zero_grad()
    outputs = mlp(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    pred_mlp = torch.argmax(mlp(X_test), axis=1)

evaluate(y_test, pred_mlp, "MLP (Non-Pretrained)")

# ======================
# 2️⃣ FT-TRANSFORMER
# ======================
ft = FTTransformer(input_dim, num_classes)
optimizer = optim.Adam(ft.parameters(), lr=0.001)

for epoch in range(10):
    optimizer.zero_grad()
    outputs = ft(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    pred_ft = torch.argmax(ft(X_test), axis=1)

evaluate(y_test, pred_ft, "FT-Transformer (Pretrained)")

# ======================
# 3️⃣ TABNET
# ======================
tabnet = get_tabnet(input_dim, num_classes)

tabnet.fit(
    X_train.numpy(),
    y_train.numpy(),
    eval_set=[(X_test.numpy(), y_test.numpy())],
    max_epochs=10,
    patience=5
)

pred_tabnet = tabnet.predict(X_test.numpy())
evaluate(y_test, pred_tabnet, "TabNet (Pretrained)")
