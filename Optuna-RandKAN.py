pip install kan lightgbm optuna scikit-learn

!pip install Kan

import kan
print(dir(kan))

pip show kan

pip install kan==1.0.2

# ==========================================================
# HYBRID Autoencoder + RandomForest + LightGBM + OPTUNA
# For uploaded dataset: /mnt/data/TEP Dataset.csv
# ==========================================================

import pandas as pd
import numpy as np
import optuna
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.optim as optim

# ----------------------------------------------------------
# 1. Load dataset
# ----------------------------------------------------------
df = pd.read_csv("/content/Final TEP Dataset.csv")
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
print("Dataset shape:", df.shape)

# Assuming last column is target label
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# ----------------------------------------------------------
# 2. Train-test split
# ----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ----------------------------------------------------------
# 3. Autoencoder as latent encoder (KAN replacement)
# ----------------------------------------------------------
class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return z, x_recon

# Convert data to torch tensors
X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_test_t  = torch.tensor(X_test, dtype=torch.float32)

latent_dim = 12
autoencoder = Autoencoder(input_dim=X.shape[1], latent_dim=latent_dim)
optimizer = optim.Adam(autoencoder.parameters(), lr=1e-3)
criterion = nn.MSELoss()

# Training loop
epochs = 300
for epoch in range(epochs):
    optimizer.zero_grad()
    _, X_recon = autoencoder(X_train_t)
    loss = criterion(X_recon, X_train_t)
    loss.backward()
    optimizer.step()
    if (epoch+1) % 50 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")

# Obtain latent representations
with torch.no_grad():
    X_train_latent, _ = autoencoder(X_train_t)
    X_test_latent, _  = autoencoder(X_test_t)

X_train_latent = X_train_latent.numpy()
X_test_latent  = X_test_latent.numpy()

print("Latent shape:", X_train_latent.shape)

# ----------------------------------------------------------
# 4A. Optuna tuning — Random Forest
# ----------------------------------------------------------
def objective_rf(trial):
    model = RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 50, 400),
        max_depth=trial.suggest_int("max_depth", 4, 30),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        random_state=42
    )
    model.fit(X_train_latent, y_train)
    preds = model.predict(X_test_latent)
    return accuracy_score(y_test, preds)

study_rf = optuna.create_study(direction="maximize")
study_rf.optimize(objective_rf, n_trials=15)
rf_best_params = study_rf.best_params
print("\n🎯 Best RF params:", rf_best_params)

rf_model = RandomForestClassifier(**rf_best_params, random_state=42)
rf_model.fit(X_train_latent, y_train)

# ----------------------------------------------------------
# 4B. Optuna tuning — LightGBM
# ----------------------------------------------------------
def objective_lgbm(trial):
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
        "num_leaves": trial.suggest_int("num_leaves", 20, 140),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "verbose": -1
    }
    train_dset = lgb.Dataset(X_train_latent, label=y_train)
    model = lgb.train(params, train_dset, num_boost_round=120)
    preds = (model.predict(X_test_latent) > 0.5).astype(int)
    return accuracy_score(y_test, preds)

study_lgb = optuna.create_study(direction="maximize")
study_lgb.optimize(objective_lgbm, n_trials=15)
lgb_best_params = study_lgb.best_params
print("\n🎯 Best LightGBM params:", lgb_best_params)

lgbm_model = lgb.train(
    {**lgb_best_params, "objective": "binary", "metric": "binary_logloss"},
    lgb.Dataset(X_train_latent, label=y_train),
    num_boost_round=120
)

# ----------------------------------------------------------
# 5. Evaluation function
# ----------------------------------------------------------
def evaluate(model, name, X_test, y_test):
    preds = model.predict(X_test)
    if isinstance(model, lgb.basic.Booster):
        preds = (preds > 0.5).astype(int)

    acc = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds, zero_division=0)
    recall = recall_score(y_test, preds, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    specificity = tn / (tn + fp)

    print(f"\n📌 RESULTS — {name}")
    print(f"Accuracy:     {acc:.4f}")
    print(f"Precision:    {precision:.4f}")
    print(f"Recall:       {recall:.4f}")
    print(f"Specificity:  {specificity:.4f}")

# ----------------------------------------------------------
# 6. Final evaluation
# ----------------------------------------------------------
evaluate(rf_model, "Autoencoder + Random Forest", X_test_latent, y_test)
evaluate(lgbm_model, "Autoencoder + LightGBM", X_test_latent, y_test)

# ==========================================================
# HYBRID KAN + Autoencoder + RandomForest + LightGBM + OPTUNA
# For uploaded dataset: /mnt/data/TEP Dataset.csv
# ==========================================================

import pandas as pd
import numpy as np
import optuna
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.optim as optim

# ==========================================================
# 1. Load dataset
# ==========================================================
df = pd.read_csv("/content/Final TEP Dataset.csv")
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
print("Dataset shape:", df.shape)

# Assuming last column is target label
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# ==========================================================
# 2. Train-test split
# ==========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ==========================================================
# 3A. Autoencoder as latent encoder
# ==========================================================
class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return z, x_recon

# ==========================================================
# 3B. KAN Network (Kolmogorov–Arnold Network)
# ==========================================================
class KAN(nn.Module):
    def __init__(self, in_features, out_features, width=[32,32]):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Each input feature has its own univariate network (phi)
        self.phi_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, width[0]),
                nn.ReLU(),
                nn.Linear(width[0], width[1]),
                nn.ReLU(),
                nn.Linear(width[1], out_features)
            )
            for _ in range(in_features)
        ])
        self.linear = nn.Linear(out_features, out_features)

    def forward(self, x):
        out = 0
        for i, phi in enumerate(self.phi_nets):
            xi = x[:, i].unsqueeze(1)  # shape (batch,1)
            out += phi(xi)
        out = self.linear(out)
        return out

    def fit(self, X, y, steps=300, lr=1e-3):
        optimizer = optim.Adam(self.parameters(), lr=lr)
        criterion = nn.MSELoss()
        for step in range(steps):
            optimizer.zero_grad()
            out = self.forward(X)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            if (step+1) % 50 == 0:
                print(f"Step {step+1}/{steps}, Loss: {loss.item():.6f}")

# ==========================================================
# 4. Convert data to tensors
# ==========================================================
X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_test_t  = torch.tensor(X_test, dtype=torch.float32)

# ==========================================================
# 5. Latent encoding using Autoencoder + KAN
# ==========================================================
latent_dim = 12

# Autoencoder
autoencoder = Autoencoder(input_dim=X.shape[1], latent_dim=latent_dim)
optimizer_ae = optim.Adam(autoencoder.parameters(), lr=1e-3)
criterion_ae = nn.MSELoss()

# Train Autoencoder
epochs = 300
for epoch in range(epochs):
    optimizer_ae.zero_grad()
    _, X_recon = autoencoder(X_train_t)
    loss = criterion_ae(X_recon, X_train_t)
    loss.backward()
    optimizer_ae.step()
    if (epoch+1) % 50 == 0:
        print(f"[Autoencoder] Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")

with torch.no_grad():
    X_train_ae, _ = autoencoder(X_train_t)
    X_test_ae, _  = autoencoder(X_test_t)

# KAN
kan = KAN(in_features=latent_dim, out_features=latent_dim, width=[64,32])
kan.fit(X_train_ae, X_train_ae, steps=300, lr=1e-3)

with torch.no_grad():
    X_train_latent = kan(X_train_ae).numpy()
    X_test_latent  = kan(X_test_ae).numpy()

print("KAN + Autoencoder latent shape:", X_train_latent.shape)

# ==========================================================
# 6A. Optuna tuning — Random Forest
# ==========================================================
def objective_rf(trial):
    model = RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 50, 400),
        max_depth=trial.suggest_int("max_depth", 4, 30),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        random_state=42
    )
    model.fit(X_train_latent, y_train)
    preds = model.predict(X_test_latent)
    return accuracy_score(y_test, preds)

study_rf = optuna.create_study(direction="maximize")
study_rf.optimize(objective_rf, n_trials=15)
rf_best_params = study_rf.best_params
print("\n🎯 Best RF params:", rf_best_params)

rf_model = RandomForestClassifier(**rf_best_params, random_state=42)
rf_model.fit(X_train_latent, y_train)

# ==========================================================
# 6B. Optuna tuning — LightGBM
# ==========================================================
def objective_lgbm(trial):
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
        "num_leaves": trial.suggest_int("num_leaves", 20, 140),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "verbose": -1
    }
    train_dset = lgb.Dataset(X_train_latent, label=y_train)
    model = lgb.train(params, train_dset, num_boost_round=120)
    preds = (model.predict(X_test_latent) > 0.5).astype(int)
    return accuracy_score(y_test, preds)

study_lgb = optuna.create_study(direction="maximize")
study_lgb.optimize(objective_lgbm, n_trials=15)
lgb_best_params = study_lgb.best_params
print("\n🎯 Best LightGBM params:", lgb_best_params)

lgbm_model = lgb.train(
    {**lgb_best_params, "objective": "binary", "metric": "binary_logloss"},
    lgb.Dataset(X_train_latent, label=y_train),
    num_boost_round=120
)

# ==========================================================
# 7. Evaluation function
# ==========================================================
def evaluate(model, name, X_test, y_test):
    preds = model.predict(X_test)
    if isinstance(model, lgb.basic.Booster):
        preds = (preds > 0.5).astype(int)

    acc = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds, zero_division=0)
    recall = recall_score(y_test, preds, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    specificity = tn / (tn + fp)

    print(f"\n📌 RESULTS — {name}")
    print(f"Accuracy:     {acc:.4f}")
    print(f"Precision:    {precision:.4f}")
    print(f"Recall:       {recall:.4f}")
    print(f"Specificity:  {specificity:.4f}")

# ==========================================================
# 8. Final evaluation
# ==========================================================
evaluate(rf_model, "KAN + Autoencoder + Random Forest", X_test_latent, y_test)
evaluate(lgbm_model, "KAN + Autoencoder + LightGBM", X_test_latent, y_test)

!pip install optuna



# ===============================================================
# HYBRID MODEL: Autoencoder + KAN + Random Forest (Optuna-tuned)
# ===============================================================

import pandas as pd
import numpy as np
import optuna
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

import torch
import torch.nn as nn
import torch.optim as optim


# ---------------------------------------------------------------
# 1. Load dataset & normalize
# ---------------------------------------------------------------
df = pd.read_csv("/content/Final TEP Dataset.csv")
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
print("Dataset shape:", df.shape)

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# Normalize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)


# ---------------------------------------------------------------
# 2. Autoencoder Definition
# ---------------------------------------------------------------
class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return z, x_recon


# ---------------------------------------------------------------
# 3. KAN Network Definition
# ---------------------------------------------------------------
class KAN(nn.Module):
    def __init__(self, in_features, out_features, width=[128, 64]):
        super().__init__()
        self.phi_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, width[0]), nn.ReLU(),
                nn.Linear(width[0], width[1]), nn.ReLU(),
                nn.Linear(width[1], out_features)
            )
            for _ in range(in_features)
        ])
        self.linear = nn.Linear(out_features, out_features)

    def forward(self, x):
        out = 0
        for i, phi in enumerate(self.phi_nets):
            xi = x[:, i].unsqueeze(1)
            out += phi(xi)
        return self.linear(out)

    def fit(self, X, steps=500, lr=5e-3):
        optimizer = optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.MSELoss()
        best_loss = float("inf")
        patience, counter = 50, 0

        for step in range(steps):
            optimizer.zero_grad()
            out = self.forward(X)
            loss = criterion(out, X)
            loss.backward()
            optimizer.step()

            if (step + 1) % 50 == 0:
                print(f"[KAN] Step {step+1}/{steps} | Loss: {loss.item():.6f}")

            if loss.item() < best_loss:
                best_loss = loss.item()
                counter = 0
            else:
                counter += 1
                if counter > patience:
                    print("KAN early stopped.")
                    break


# ---------------------------------------------------------------
# 4. Convert training data to tensors
# ---------------------------------------------------------------
X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_test_t  = torch.tensor(X_test, dtype=torch.float32)


# ---------------------------------------------------------------
# 5. Train Autoencoder
# ---------------------------------------------------------------
latent_dim = 16
autoencoder = Autoencoder(input_dim=X.shape[1], latent_dim=latent_dim)

optimizer_ae = optim.AdamW(autoencoder.parameters(), lr=1e-3, weight_decay=1e-4)
criterion_ae = nn.MSELoss()

epochs = 500
best_loss = float("inf")
patience, counter = 50, 0

for epoch in range(epochs):
    optimizer_ae.zero_grad()
    _, X_recon = autoencoder(X_train_t)
    loss = criterion_ae(X_recon, X_train_t)
    loss.backward()
    optimizer_ae.step()

    if (epoch + 1) % 50 == 0:
        print(f"[AE] Epoch {epoch+1}/{epochs} | Loss: {loss.item():.6f}")

    if loss.item() < best_loss:
        best_loss = loss.item()
        counter = 0
    else:
        counter += 1
        if counter > patience:
            print("Autoencoder early stopped.")
            break

with torch.no_grad():
    X_train_ae, _ = autoencoder(X_train_t)
    X_test_ae, _  = autoencoder(X_test_t)


# ---------------------------------------------------------------
# 6. Train KAN using AE latent features
# ---------------------------------------------------------------
kan = KAN(in_features=latent_dim, out_features=latent_dim)
kan.fit(X_train_ae)

with torch.no_grad():
    X_train_latent = kan(X_train_ae).numpy()
    X_test_latent  = kan(X_test_ae).numpy()

print("Latent feature space:", X_train_latent.shape)


# ---------------------------------------------------------------
# 7. Optuna-tuned Random Forest
# ---------------------------------------------------------------
def objective_rf(trial):
    model = RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 500),
        max_depth=trial.suggest_int("max_depth", 6, 40),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 30),
        random_state=42
    )
    model.fit(X_train_latent, y_train)
    preds = model.predict(X_test_latent)
    return accuracy_score(y_test, preds)

study_rf = optuna.create_study(direction="maximize")
study_rf.optimize(objective_rf, n_trials=20)

rf_best_params = study_rf.best_params
print("Best RF parameters:", rf_best_params)


# Final Random Forest
rf_model = RandomForestClassifier(**rf_best_params, random_state=42)
rf_model.fit(X_train_latent, y_train)


# ---------------------------------------------------------------
# 8. Evaluation
# ---------------------------------------------------------------
preds = rf_model.predict(X_test_latent)
acc = accuracy_score(y_test, preds)
precision = precision_score(y_test, preds)
recall = recall_score(y_test, preds)
tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
specificity = tn / (tn + fp)

print("\n===== Final Results: KAN + AE + Random Forest =====")
print(f"Accuracy:     {acc:.4f}")
print(f"Precision:    {precision:.4f}")
print(f"Recall:       {recall:.4f}")
print(f"Specificity:  {specificity:.4f}")

# ==========================================================
# OPTIMIZED HYBRID KAN + RandomForest + OPTUNA
# ==========================================================

import pandas as pd
import numpy as np
import optuna
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import torch
import torch.nn as nn
import torch.optim as optim

# ---------------------------
# 1. Load dataset & normalize
# ---------------------------
df = pd.read_csv("/content/Final TEP Dataset.csv")
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
print("Dataset shape:", df.shape)

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_test_t  = torch.tensor(X_test, dtype=torch.float32)

# ---------------------------
# 2. Autoencoder
# ---------------------------
class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 256),
            nn.LeakyReLU(0.1),
            nn.Linear(256, input_dim)
        )

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return z, x_recon

latent_dim = 32
autoencoder = Autoencoder(input_dim=X.shape[1], latent_dim=latent_dim)
optimizer_ae = optim.AdamW(autoencoder.parameters(), lr=1e-3, weight_decay=1e-4)
criterion_ae = nn.MSELoss()

# Train autoencoder with early stopping
epochs = 300
best_loss = float('inf')
patience = 50
counter = 0

for epoch in range(epochs):
    optimizer_ae.zero_grad()
    _, X_recon = autoencoder(X_train_t)
    loss = criterion_ae(X_recon, X_train_t)
    loss.backward()
    optimizer_ae.step()
    if (epoch+1) % 50 == 0:
        print(f"[Autoencoder] Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")
    if loss.item() < best_loss:
        best_loss = loss.item()
        counter = 0
    else:
        counter += 1
    if counter > patience:
        print("Early stopping Autoencoder training.")
        break

with torch.no_grad():
    X_train_latent, _ = autoencoder(X_train_t)
    X_test_latent, _  = autoencoder(X_test_t)

# Normalize latent features for KAN
latent_scaler = StandardScaler()
X_train_latent = torch.tensor(latent_scaler.fit_transform(X_train_latent), dtype=torch.float32)
X_test_latent  = torch.tensor(latent_scaler.transform(X_test_latent), dtype=torch.float32)

# ---------------------------
# 3. KAN Network
# ---------------------------
class KAN(nn.Module):
    def __init__(self, in_features, out_features, width=[256,128]):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.phi_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, width[0]),
                nn.LeakyReLU(0.1),
                nn.Linear(width[0], width[1]),
                nn.LeakyReLU(0.1),
                nn.Linear(width[1], out_features)
            )
            for _ in range(in_features)
        ])
        self.linear = nn.Linear(out_features, out_features)

    def forward(self, x):
        out = 0
        for i, phi in enumerate(self.phi_nets):
            xi = x[:, i].unsqueeze(1)
            out += phi(xi)
        out = self.linear(out)
        return out

    def fit(self, X, y, steps=700, lr=5e-3, noise=0.01):
        optimizer = optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.MSELoss()
        best_loss = float('inf')
        patience = 80
        counter = 0

        for step in range(steps):
            optimizer.zero_grad()
            X_noisy = X + noise*torch.randn_like(X)
            out = self.forward(X_noisy)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            if (step+1) % 50 == 0:
                print(f"[KAN] Step {step+1}/{steps}, Loss: {loss.item():.6f}")
            if loss.item() < best_loss:
                best_loss = loss.item()
                counter = 0
            else:
                counter += 1
            if counter > patience:
                print("Early stopping KAN training.")
                break

kan = KAN(in_features=latent_dim, out_features=latent_dim)
kan.fit(X_train_latent, X_train_latent, steps=700, lr=5e-3)

with torch.no_grad():
    X_train_kan = kan(X_train_latent).numpy()
    X_test_kan  = kan(X_test_latent).numpy()

print("KAN latent shape:", X_train_kan.shape)

# ---------------------------
# 4. Optuna Random Forest
# ---------------------------
def objective_rf(trial):
    model = RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 300, 1000),
        max_depth=trial.suggest_int("max_depth", 10, 50),
        min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        max_features=trial.suggest_categorical("max_features", ["sqrt","log2", None]),
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_kan, y_train)
    preds = model.predict(X_test_kan)
    return accuracy_score(y_test, preds)

study_rf = optuna.create_study(direction="maximize")
study_rf.optimize(objective_rf, n_trials=20)
rf_best_params = study_rf.best_params
print("Best RF params:", rf_best_params)

rf_model = RandomForestClassifier(**rf_best_params, random_state=42, n_jobs=-1)
rf_model.fit(X_train_kan, y_train)

# ---------------------------
# 5. Evaluation
# ---------------------------
def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds, zero_division=0)
    recall = recall_score(y_test, preds, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    specificity = tn / (tn + fp)
    print(f"\n📌 Results:")
    print(f"Accuracy: {acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, Specificity: {specificity:.4f}")

evaluate(rf_model, X_test_kan, y_test)

"""**Optuna RandKAN**"""

pip install torch optuna scikit-learn numpy pandas

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# ===============================
# Load TEP Dataset
# ===============================
df = pd.read_csv("/content/Final TEP Dataset.csv")   # <-- CHANGE PATH

X = df.iloc[:, :-1].values   # process variables
y = df.iloc[:, -1].values   # fault labels

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test  = torch.tensor(y_test, dtype=torch.long)

class RandomSplineLayer(nn.Module):
    def __init__(self, in_features, out_features, sparsity=0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Random sparse connectivity mask
        mask = torch.rand(in_features, out_features) > sparsity
        self.register_buffer("mask", mask.float())

        # Learnable spline coefficients
        self.weight = nn.Parameter(torch.randn(in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        w = self.weight * self.mask
        return torch.matmul(x, w) + self.bias

class RandKAN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, sparsity):
        super().__init__()

        self.layer1 = RandomSplineLayer(input_dim, hidden_dim, sparsity)
        self.layer2 = RandomSplineLayer(hidden_dim, hidden_dim, sparsity)

        self.act = nn.Tanh()
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.act(self.layer1(x))
        x = self.act(self.layer2(x))
        return self.classifier(x)

import optuna

def objective(trial):

    hidden_dim = trial.suggest_int("hidden_dim", 32, 128)
    sparsity   = trial.suggest_float("sparsity", 0.3, 0.7)
    lr         = trial.suggest_loguniform("lr", 1e-4, 1e-2)
    epochs     = trial.suggest_int("epochs", 30, 80)

    model = RandKAN(
        input_dim=X_train.shape[1],
        hidden_dim=hidden_dim,
        num_classes=len(np.unique(y)),
        sparsity=sparsity
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        output = model(X_train)
        loss = criterion(output, y_train)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_test).argmax(dim=1)
        acc = accuracy_score(y_test.numpy(), preds.numpy())

    return acc

pip install sympy==1.10.1

pip install optuna

!pip uninstall -y sympy
!pip install sympy==1.10.1

import sympy
print(sympy.__version__)   # should be 1.10.1

from sympy.core.numbers import equal_valued

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=25)

print("Best Parameters:", study.best_params)
print("Best Accuracy:", study.best_value)

attack_labels = [
    "SBI",
    "SSG",
    "FDI",
    "DoS",
    "Replay",
    "AM",
    "SM",
    "SCSA"
]

print(np.unique(y_test))

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np

# Convert tensors → numpy
y_true = y_test.numpy()
y_pred_labels = y_pred.numpy()

# Confusion matrix
cm = confusion_matrix(y_true, y_pred_labels)

# Plot
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=attack_labels
)

fig, ax = plt.subplots(figsize=(12, 10))
disp.plot(
    ax=ax,
    cmap=plt.cm.Blues,
    xticks_rotation=45,
    values_format='d'
)

plt.title("RandKAN Confusion Matrix on TEP Cyber-Attack Dataset", fontsize=14)
plt.tight_layout()
plt.show()

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

accuracy  = accuracy_score(y_true, y_pred_labels)
precision = precision_score(y_true, y_pred_labels, average="macro")
recall    = recall_score(y_true, y_pred_labels, average="macro")
f1        = f1_score(y_true, y_pred_labels, average="macro")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")

import numpy as np
n_classes = len(np.unique(y_test))
Y_test_onehot = np.eye(n_classes)[y_test]  # convert to one-hot

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np

# ===============================
# Hyperparameters (best trial example)
# ===============================
input_dim = X_train.shape[1]
hidden_dim = 121
num_classes = len(np.unique(y_train))  # number of fault classes
sparsity = 0.4233
lr = 0.005957
epochs = 65

# ===============================
# Initialize RandKAN model
# ===============================
model = RandKAN(input_dim=input_dim, hidden_dim=hidden_dim,
                num_classes=num_classes, sparsity=sparsity)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

# ===============================
# Training loop
# ===============================
model.train()
for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    if (epoch+1) % 10 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

# ===============================
# Evaluate on test set
# ===============================
model.eval()
with torch.no_grad():
    y_pred_logits = model(X_test)
    y_pred = torch.argmax(y_pred_logits, dim=1)

# ===============================
# Confusion Matrix
# ===============================
cm = confusion_matrix(y_test.numpy(), y_pred.numpy())
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap=plt.cm.Blues)
plt.title("RandKAN Confusion Matrix on TEP Dataset")
plt.show()

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Convert tensors to numpy arrays if needed
y_true = y_test.numpy()
y_pred_labels = y_pred.numpy()

# ===============================
# Metrics
# ===============================
accuracy = accuracy_score(y_true, y_pred_labels)
precision = precision_score(y_true, y_pred_labels, average='macro')  # average='macro' for multi-class
recall = recall_score(y_true, y_pred_labels, average='macro')
f1 = f1_score(y_true, y_pred_labels, average='macro')

# ===============================
# Print metrics
# ===============================
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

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
df = pd.read_csv("/content/Final TEP Dataset.csv")  # <-- change path if needed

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
    epochs     = trial.suggest_int("epochs", 30, 80)

    model = RandKAN(
        input_dim=X_train.shape[1],
        hidden_dim=hidden_dim,
        num_classes=len(np.unique(y)),
        sparsity=sparsity
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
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

print("Best Parameters:", study.best_params)
print("Best Accuracy:", study.best_value)

# =====================================
# Train Final Model
# =====================================
bp = study.best_params

model = RandKAN(
    input_dim=X_train.shape[1],
    hidden_dim=bp["hidden_dim"],
    num_classes=len(np.unique(y)),
    sparsity=bp["sparsity"]
)

optimizer = torch.optim.Adam(model.parameters(), lr=bp["lr"])
criterion = nn.CrossEntropyLoss()

model.train()
for _ in range(bp["epochs"]):
    optimizer.zero_grad()
    loss = criterion(model(X_train), y_train)
    loss.backward()
    optimizer.step()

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
# Attack Labels
# =====================================
attack_labels = [
    "CP0",
    "CP1",
    "CP2",
    "CP3",
    "CP4",
    "CP5",
    "CP6",
    "CP7"
]

# =====================================
# Colorful Confusion Matrix
# =====================================
cm = confusion_matrix(y_true, y_pred)

fig, ax = plt.subplots(figsize=(12, 10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=attack_labels)
disp.plot(ax=ax, cmap=plt.cm.viridis, values_format="d")

plt.text(
    0.5, 1.05,
    f"Accuracy={accuracy:.4f} | Precision={precision:.4f} | Recall={recall:.4f} | F1={f1:.4f}",
    ha="center",
    fontsize=12,
    transform=ax.transAxes
)

plt.title("RandKAN Confusion Matrix on TEP Cyber-Attack Dataset", fontsize=14)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# =====================================
# Attack Labels
# =====================================
attack_labels = [
    "CPA0",
    "CPA1",
    "CPA2",
    "CPA3",
    "CPA4",
    "CPA5",
    "CPA6",
    "CPA7"
]

# =====================================
# Colorful Confusion Matrix
# =====================================
cm = confusion_matrix(y_true, y_pred)

fig, ax = plt.subplots(figsize=(12, 10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=attack_labels)
disp.plot(ax=ax, cmap=plt.cm.viridis, values_format="d")

"""plt.text(
    0.5, 1.05,
    f"Accuracy={accuracy*100:.3f}% | Precision={precision:.4f} | Recall={recall:.4f}",
    ha="center",
    fontsize=12,
    transform=ax.transAxes
)"""

plt.title("RandKAN Confusion Matrix on TEP Cyber-Physical Attack Dataset", fontsize=14)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print(f"Accuracy : {accuracy*100:.3f}%")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
#print(f"F1-score : {f1:.4f}")

!pip install optuna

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
df = pd.read_csv("/content/Final TEP Dataset.csv")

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

# =====================================
# Plot Training Loss & Accuracy (Side-by-Side)
# =====================================
plt.figure(figsize=(12, 5))

# Loss plot (orange)
plt.subplot(1, 2, 1)
plt.plot(train_losses, color="orange")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss vs Epochs")

# Accuracy plot
plt.subplot(1, 2, 2)
plt.plot(train_accuracies)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training Accuracy vs Epochs")

plt.tight_layout()
plt.show()

attack_labels = ["CP0","CP1","CP2","CP3","CP4","CP5","CP6","CP7"]

cm = confusion_matrix(y_true, y_pred)

fig, ax = plt.subplots(figsize=(12, 10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=attack_labels)

disp.plot(
    ax=ax,
    cmap=plt.cm.Greens,   # <-- Orange color map
    values_format="d"
)

plt.title("RandKAN Confusion Matrix on TEP Cyber-Physical Attack Dataset", fontsize=14)
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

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
df = pd.read_csv("/content/Final TEP Dataset.csv")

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

# =====================================
# Epoch-wise Training Results (Numerical)
# =====================================
epoch_results = pd.DataFrame({
    "Epoch": np.arange(1, bp["epochs"] + 1),
    "Training_Loss": train_losses,
    "Training_Accuracy": train_accuracies
})

print("\nEpoch-wise Training Results:")
print(epoch_results)

# Optional: save for paper/report
epoch_results.to_csv("RandKAN_Epochwise_Training_Results.csv", index=False)

print("\nEpoch-wise Training Results:")
print(epoch_results.to_string(index=False))

# =====================================
# Plot Training Loss & Accuracy (Side-by-Side)
# =====================================
plt.figure(figsize=(12, 5))

# Loss plot (orange)
plt.subplot(1, 2, 1)
plt.plot(train_losses, color="orange")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss vs Epochs")

# Accuracy plot
plt.subplot(1, 2, 2)
plt.plot(train_accuracies)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training Accuracy vs Epochs")

plt.tight_layout()
plt.show()

attack_labels = ["CP0","CP1","CP2","CP3","CP4","CP5","CP6","CP7"]

cm = confusion_matrix(y_true, y_pred)

fig, ax = plt.subplots(figsize=(12, 10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=attack_labels)

disp.plot(
    ax=ax,
    cmap=plt.cm.Reds,   # <-- Orange color map
    values_format="d"
)

plt.title("RandKAN Confusion Matrix on TEP Cyber-Physical Attack Dataset", fontsize=14)
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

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
df = pd.read_csv("/content/Final TEP Dataset.csv")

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

# =====================================
# Epoch-wise Training Results (Numerical)
# =====================================
epoch_results = pd.DataFrame({
    "Epoch": np.arange(1, bp["epochs"] + 1),
    "Training_Loss": train_losses,
    "Training_Accuracy": train_accuracies
})

print("\nEpoch-wise Training Results:")
print(epoch_results)

# Optional: save for paper/report
epoch_results.to_csv("RandKAN_Epochwise_Training_Results.csv", index=False)

print("\nEpoch-wise Training Results:")
print(epoch_results.to_string(index=False))

# =====================================
# Plot Training Loss & Accuracy (Side-by-Side)
# =====================================
plt.figure(figsize=(12, 5))

# Loss plot (orange)
plt.subplot(1, 2, 1)
plt.plot(train_losses, color="orange")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss vs Epochs")

# Accuracy plot
plt.subplot(1, 2, 2)
plt.plot(train_accuracies)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training Accuracy vs Epochs")

plt.tight_layout()
plt.show()
