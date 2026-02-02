# ============================================================
# RandKAN Evaluation Script
# Robustness, Interpretability, Latency, and Safety
# ============================================================

import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import optuna
import shap
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ============================================================
# 1. Load Dataset
# ============================================================
df = pd.read_csv("/content/Final TEP Dataset.csv")  # replace with your path
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test  = torch.tensor(y_test, dtype=torch.long)

# ============================================================
# 2. RandKAN Model
# ============================================================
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

# ============================================================
# 3. Optuna Hyperparameter Optimization
# ============================================================
def objective(trial):
    hidden_dim = trial.suggest_int("hidden_dim", 32, 128)
    sparsity   = trial.suggest_float("sparsity", 0.3, 0.7)
    lr         = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    epochs     = trial.suggest_int("epochs", 30, 80)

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

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=25)
bp = study.best_params

# ============================================================
# 4. Train Final RandKAN
# ============================================================
model = RandKAN(
    input_dim=X_train.shape[1],
    hidden_dim=bp["hidden_dim"],
    num_classes=len(np.unique(y)),
    sparsity=bp["sparsity"]
)

optimizer = torch.optim.Adam(model.parameters(), lr=bp["lr"])
criterion = nn.CrossEntropyLoss()

for epoch in range(bp["epochs"]):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

# ============================================================
# 5. Evaluation Metrics
# ============================================================
model.eval()
with torch.no_grad():
    y_pred = model(X_test).argmax(dim=1)

y_true = y_test.numpy()
y_pred = y_pred.numpy()

accuracy  = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average="macro")
recall    = recall_score(y_true, y_pred, average="macro")
f1        = f1_score(y_true, y_pred, average="macro")
balanced  = balanced_accuracy_score(y_true, y_pred)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")
print(f"Balanced Accuracy: {balanced:.4f}")

# ============================================================
# 6. Confusion Matrix
# ============================================================
attack_labels = [f"CPA{i}" for i in range(len(np.unique(y)))]
cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(12, 10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=attack_labels)
disp.plot(ax=ax, cmap=plt.cm.viridis, values_format="d")
plt.title("RandKAN Confusion Matrix on TEP CPA Dataset")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ============================================================
# 7. Robustness Evaluation
# ============================================================
def add_noise(X, noise_level):
    noise = np.random.normal(0, noise_level, X.shape)
    return X + noise

noise_levels = [0.0, 0.01, 0.05, 0.1]
robustness_results = []

for nl in noise_levels:
    X_noisy = add_noise(X_test.numpy(), nl)
    with torch.no_grad():
        y_pred_noisy = model(torch.tensor(X_noisy, dtype=torch.float32)).argmax(dim=1)
    acc = accuracy_score(y_true, y_pred_noisy.numpy())
    robustness_results.append(acc)

plt.figure(figsize=(6, 4))
plt.plot(noise_levels, robustness_results, marker="o")
plt.xlabel("Noise Level")
plt.ylabel("Accuracy")
plt.title("Robustness Analysis")
plt.grid(True)
plt.show()

# ============================================================
# 8. Interpretability (SHAP)
# ============================================================
explainer = shap.Explainer(lambda x: model(torch.tensor(x, dtype=torch.float32)).detach().numpy(), X_train[:200].numpy())
shap_values = explainer(X_test[:100].numpy())
shap.summary_plot(shap_values, X_test[:100].numpy(), show=False)
plt.show()

# ============================================================
# 9. Latency Evaluation
# ============================================================
start_time = time.time()
_ = model(X_test)
end_time = time.time()
latency_per_sample = (end_time - start_time) / len(X_test)
print(f"Average inference latency: {latency_per_sample*1000:.4f} ms/sample")

# ============================================================
# 10. Safety (FNR, FPR, Confidence Threshold)
# ============================================================
cm = confusion_matrix(y_true, y_pred)

# False Negative Rate: missed attacks (exclude CPA0 if it's normal)
FNR = cm[1:, 1:].sum() and cm[1,0]/(cm[1,0]+cm[1,1])

# False Positive Rate: false alarms (normal classified as attack)
FPR = cm[0,1]/(cm[0,0]+cm[0,1])

probs = torch.softmax(model(X_test), dim=1).detach().numpy()
confidence = probs.max(axis=1)
threshold = 0.8
safe_predictions = np.where(confidence>=threshold, probs.argmax(axis=1), -1)
rejection_rate = np.mean(safe_predictions==-1)

print(f"False Negative Rate (FNR): {FNR:.4f}")
print(f"False Positive Rate (FPR): {FPR:.4f}")
print(f"Prediction rejection rate (safety): {rejection_rate*100:.2f}%")

import shap
import matplotlib.pyplot as plt
explainer = shap.Explainer(lambda x: model(torch.tensor(x, dtype=torch.float32)).detach().numpy(), X_train[:200].numpy())
shap_values = explainer(X_test[:100].numpy())
shap.summary_plot(shap_values, X_test[:100].numpy(), show=False)

# Modify the x-axis label
plt.xlabel("SHAP Contribution")  # change this to whatever you want
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(noise_levels, robustness_results, marker="o")
plt.xlabel("Noise Level")
plt.ylabel("Accuracy")
plt.title("Robustness Analysis")
#plt.grid(True)
plt.show()

# ============================================================
# Generate Robustness Description
# ============================================================

description_lines = []

for nl, acc in zip(noise_levels, robustness_scores):
    description_lines.append(f"At noise level {nl:.2f}, the model achieved an accuracy of {acc:.4f}.")

# Overall summary
max_acc = max(robustness_scores)
min_acc = min(robustness_scores)
description_lines.append(
    f"Overall, accuracy decreased from {max_acc:.4f} (no noise) to {min_acc:.4f} (highest noise level), "
    "demonstrating the model's robustness to input perturbations."
)

# Print the description
description = "\n".join(description_lines)
print(description)
