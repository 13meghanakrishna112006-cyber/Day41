import time
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load dataset
train = pd.read_csv(r"C:\Users\gagan\OneDrive\Desktop\Internship\Day_41\sign_mnist_train.csv")

# Features and labels
X = train.drop("label", axis=1)
y = train["label"]

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 3. Scale data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------------------
# 🔴 WITHOUT PCA (784 features)
# ---------------------------
start = time.time()

model1 = LogisticRegression(max_iter=1000)
model1.fit(X_train, y_train)

time_raw = time.time() - start

y_pred1 = model1.predict(X_test)
acc_raw = accuracy_score(y_test, y_pred1)

# ---------------------------
# 🟢 WITH PCA (50 features)
# ---------------------------
pca = PCA(n_components=50)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

start = time.time()

model2 = LogisticRegression(max_iter=1000)
model2.fit(X_train_pca, y_train)

time_pca = time.time() - start

y_pred2 = model2.predict(X_test_pca)
acc_pca = accuracy_score(y_test, y_pred2)

# ---------------------------
# 📊 Results
# ---------------------------
print("Without PCA (784 features):")
print("Time:", round(time_raw, 2), "sec")
print("Accuracy:", round(acc_raw, 4))

print("\nWith PCA (50 features):")
print("Time:", round(time_pca, 2), "sec")
print("Accuracy:", round(acc_pca, 4))

# Speedup Factor
speedup = time_raw / time_pca
print("\n⚡ Speedup Factor:", round(speedup, 2), "x")