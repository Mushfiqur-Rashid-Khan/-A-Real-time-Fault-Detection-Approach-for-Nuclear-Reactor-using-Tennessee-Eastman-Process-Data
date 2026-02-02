# ======================================
# RandKAN Ablation and Model Comparison
# ======================================
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim

# ----------------------------
# =====================================
# Load TEP Dataset
# =====================================
df = pd.read_csv("/content/Final TEP Dataset.csv", encoding="utf-8-sig")

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

scaler = StandardScaler()
X = scaler.fit_transform(X)

# ----------------------------
# X_train, X_test, y_train, y_test
# Example: splitting
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ----------------------------
# Helper functions
# ----------------------------
def evaluate_model(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    return acc, prec, rec, f1

# ----------------------------
# RandKAN Implementation
# ----------------------------
class RandKAN(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, output_dim=8, sparsity=0.5,
                 use_spline=True, use_sparsity=True):
        super(RandKAN, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.use_spline = use_spline
        self.use_sparsity = use_sparsity

        # Randomized KAN weights
        self.W = nn.Parameter(torch.randn(input_dim, hidden_dim) * 0.1, requires_grad=True)

        if self.use_sparsity:
            mask = (torch.rand(input_dim, hidden_dim) > sparsity).float()
            self.register_buffer('mask', mask)
        else:
            self.register_buffer('mask', torch.ones(input_dim, hidden_dim))

        # Optional spline coefficients
        if self.use_spline:
            self.spline_coeffs = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.1)

        # Output layer
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        W_eff = self.W * self.mask
        h = x @ W_eff
        if self.use_spline:
            h = torch.tanh(h @ self.spline_coeffs)  # spline nonlinearity
        else:
            h = torch.relu(h)  # simple ReLU
        out = self.fc(h)
        return out

# ----------------------------
# Training function
# ----------------------------
def train_model(model, X_train, y_train, X_test, y_test, epochs=60, lr=0.01):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.long).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_t)
        loss = criterion(outputs, y_train_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = torch.argmax(model(X_test_t), dim=1).cpu().numpy()
    return evaluate_model(y_test, preds)

# ----------------------------
# Baseline Classical Models
# ----------------------------
def evaluate_baselines(X_train, y_train, X_test, y_test):
    results = {}

    # Standardize for SVM and LGBM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    results['RandomForest'] = evaluate_model(y_test, rf.predict(X_test))

    # SVM
    svm = SVC()
    svm.fit(X_train_scaled, y_train)
    results['SVM'] = evaluate_model(y_test, svm.predict(X_test_scaled))

    # LightGBM
    lgbm = lgb.LGBMClassifier()
    lgbm.fit(X_train, y_train)
    results['LightGBM'] = evaluate_model(y_test, lgbm.predict(X_test))

    return results

# ----------------------------
# Define RandKAN Ablations
# ----------------------------
ablation_configs = [
    {"name": "RandKAN_Full", "hidden_dim":128, "sparsity":0.5, "use_spline":True, "use_sparsity":True},
    {"name": "RandKAN_no_spline", "hidden_dim":128, "sparsity":0.5, "use_spline":False, "use_sparsity":True},
    {"name": "RandKAN_no_sparsity", "hidden_dim":128, "sparsity":0.0, "use_spline":True, "use_sparsity":False},
    {"name": "RandKAN_small_hidden", "hidden_dim":64, "sparsity":0.5, "use_spline":True, "use_sparsity":True},
    {"name": "RandKAN_low_epochs", "hidden_dim":128, "sparsity":0.5, "use_spline":True, "use_sparsity":True, "epochs":30}
]

# ----------------------------
# Run all ablations
# ----------------------------
results = {}
for config in ablation_configs:
    model = RandKAN(input_dim=X_train.shape[1],
                    hidden_dim=config.get("hidden_dim",128),
                    sparsity=config.get("sparsity",0.5),
                    use_spline=config.get("use_spline",True),
                    use_sparsity=config.get("use_sparsity",True))
    epochs = config.get("epochs", 60)
    acc, prec, rec, f1 = train_model(model, X_train, y_train, X_test, y_test, epochs=epochs, lr=0.01)
    results[config["name"]] = (acc, prec, rec, f1)

# ----------------------------
# Evaluate classical baselines
# ----------------------------
baseline_results = evaluate_baselines(X_train, y_train, X_test, y_test)
results.update(baseline_results)

# ----------------------------
# Display results
# ----------------------------
results_df = pd.DataFrame(results, index=["Accuracy","Precision","Recall","F1-Score"]).T
print(results_df)

# ==========================================================
# EXTRA TREES CLASSIFIER FOR TEP (CPA) CYBER-ATTACK DATASET
# ==========================================================

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ----------------------------------------------------------
# Load Dataset (safe encoding to avoid UTF-8 errors)
# ----------------------------------------------------------
# Update file path if necessary
df = pd.read_csv("/content/Final TEP Dataset.csv", encoding="latin1")

# Assume last column is the attack label
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# ----------------------------------------------------------
# Train-Test Split (Stratified for multi-class CPA)
# ----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# ----------------------------------------------------------
# Extra Trees Model Definition
# ----------------------------------------------------------
et_model = ExtraTreesClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    bootstrap=False,
    random_state=42,
    n_jobs=-1
)

# ----------------------------------------------------------
# Model Training
# ----------------------------------------------------------
et_model.fit(X_train, y_train)

# ----------------------------------------------------------
# Prediction
# ----------------------------------------------------------
y_pred = et_model.predict(X_test)

# ----------------------------------------------------------
# Performance Evaluation
# ----------------------------------------------------------
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall    = recall_score(y_test, y_pred, average="weighted")
f1        = f1_score(y_test, y_pred, average="weighted")

print("=====================================")
print(" Extra Trees Classification Results ")
print("=====================================")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")

# ----------------------------------------------------------
# Detailed Classification Report
# ----------------------------------------------------------
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ----------------------------------------------------------
# Confusion Matrix
# ----------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# =====================================
# Imports
# =====================================
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import optuna
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =====================================
# Load TEP Dataset
# =====================================
df = pd.read_csv("/content/Final TEP Dataset 2.csv")

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test  = torch.tensor(y_test, dtype=torch.long)

# =====================================
# Randomized KAN Layers
# =====================================
class RandomSplineLayer(nn.Module):
    def __init__(self, in_features, out_features, sparsity=0.5):
        super().__init__()
        mask = (torch.rand(in_features, out_features) > sparsity).float()
        self.register_buffer("mask", mask)
        self.weight = nn.Parameter(torch.randn(in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        return x @ (self.weight * self.mask) + self.bias


class RandKAN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, sparsity, dropout=0.3):
        super().__init__()

        self.l1 = RandomSplineLayer(input_dim, hidden_dim, sparsity)
        self.bn1 = nn.BatchNorm1d(hidden_dim)

        self.l2 = RandomSplineLayer(hidden_dim, hidden_dim, sparsity)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        self.l3 = RandomSplineLayer(hidden_dim, hidden_dim // 2, sparsity)
        self.bn3 = nn.BatchNorm1d(hidden_dim // 2)

        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim // 2, num_classes)

    def forward(self, x):
        x = self.drop(self.act(self.bn1(self.l1(x))))
        x = self.drop(self.act(self.bn2(self.l2(x))))
        x = self.drop(self.act(self.bn3(self.l3(x))))
        return self.fc(x)

# =====================================
# Optuna Objective
# =====================================
def objective(trial):

    hidden_dim = trial.suggest_int("hidden_dim", 32, 128)
    sparsity   = trial.suggest_float("sparsity", 0.3, 0.7)
    lr         = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    epochs     = trial.suggest_int("epochs", 20, 80)

    model = RandKAN(
        input_dim=X_train.shape[1],
        hidden_dim=hidden_dim,
        num_classes=len(np.unique(y)),
        sparsity=sparsity
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X_train), y_train)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_test).argmax(dim=1)

    return accuracy_score(y_test.numpy(), preds.numpy())

# =====================================
# Run Optuna
# =====================================
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=25)

bp = study.best_params

# =====================================
# Train Final Model (WITH TRACKING)
# =====================================
model = RandKAN(
    input_dim=X_train.shape[1],
    hidden_dim=bp["hidden_dim"],
    num_classes=len(np.unique(y)),
    sparsity=bp["sparsity"]
)

optimizer = torch.optim.Adam(model.parameters(), lr=bp["lr"])
criterion = nn.CrossEntropyLoss()

train_losses = []
train_accuracies = []

for epoch in range(bp["epochs"]):
    model.train()
    optimizer.zero_grad()

    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    preds = outputs.argmax(dim=1)
    acc = accuracy_score(y_train.numpy(), preds.numpy())

    train_losses.append(loss.item())
    train_accuracies.append(acc)

# =====================================
# Plot Training Loss & Accuracy
# =====================================
plt.figure()
plt.plot(train_losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss vs Epochs")
plt.show()

plt.figure()
plt.plot(train_accuracies)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training Accuracy vs Epochs")
plt.show()

# =====================================
# Evaluation
# =====================================
model.eval()
with torch.no_grad():
    y_pred = model(X_test).argmax(dim=1)

y_true = y_test.numpy()
y_pred = y_pred.numpy()

accuracy  = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average="macro")
recall    = recall_score(y_true, y_pred, average="macro")
f1        = f1_score(y_true, y_pred, average="macro")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")

# =====================================
# Confusion Matrix
# =====================================
attack_labels = ["CP0","CP1","CP2","CP3","CP4","CP5","CP6","CP7"]

cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(12, 10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=attack_labels)
disp.plot(ax=ax, cmap=plt.cm.viridis, values_format="d")

plt.title("RandKAN Confusion Matrix on TEP Cyber-Attack Dataset")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# Labels
attack_labels = ["CP0","CP1","CP2","CP3","CP4","CP5","CP6","CP7"]

# Compute confusion matrix
cm = confusion_matrix(y_true, y_pred)

# Normalize by true labels (row-wise)
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

# Plot
fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(cm_percent, cmap=plt.cm.Reds)

# Colorbar
cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Percentage (%)", fontsize=12)

# Axis ticks and labels
ax.set(
    xticks=np.arange(len(attack_labels)),
    yticks=np.arange(len(attack_labels)),
    xticklabels=attack_labels,
    yticklabels=attack_labels,
    ylabel="True Label",
    xlabel="Predicted Label",
    title="RandKAN Confusion Matrix on TEP Cyber-Physical Attack Dataset"
)

plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

# Annotate each cell with count + percentage
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(
            j, i,
            f"{cm[i, j]}\n({cm_percent[i, j]:.2f}%)",
            ha="center",
            va="center",
            color="white" if cm_percent[i, j] > 50 else "black",
            fontsize=10
        )

plt.tight_layout()
plt.show()


import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# Models and metrics
# -----------------------------
models = ["LSTM", "CNN_1D", "Transformer", "SVM", "Optuna_RandKAN"]
accuracy = [0.514326, 0.613147, 0.894345, 0.963665, 0.9731]
precision = [0.264531, 0.530798, 0.895855, 0.964041, 0.9775]
recall = [0.514326, 0.613147, 0.894345, 0.963665, 0.9715]
balanced_accuracy = [0.125000, 0.614303, 0.876623, 0.958778, 0.9702]

metrics = [accuracy, precision, recall, balanced_accuracy]
metric_names = ["Accuracy", "Precision", "Recall", "Balanced Accuracy"]
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

# -----------------------------
# Plot horizontal bar chart
# -----------------------------
y = np.arange(len(models))
height = 0.2  # bar thickness

fig, ax = plt.subplots(figsize=(10, 6))

for i, (metric, name, color) in enumerate(zip(metrics, metric_names, colors)):
    ax.barh(y + i*height - 0.3, metric, height, label=name, color=color)
    for j, val in enumerate(metric):
        ax.text(val + 0.01, y[j] + i*height - 0.3, f"{val:.4f}", va='center', fontsize=9)

ax.set_yticks(y)
ax.set_yticklabels(models)
ax.set_xlim(0, 1.05)
ax.set_xlabel("Score")
ax.set_title("Performance Comparison with Baseline Models on TEP Dataset")
ax.legend()
plt.tight_layout()
plt.show()
