import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 1. Load dataset
df = pd.read_csv("WineQT.csv")

# 2. Features and target
X = df.drop("quality", axis=1)
y = df["quality"]

# Convert quality into 2 groups (optional but useful)
# Low (<=5) and High (>5)
y_group = ["Low" if q <= 5 else "High" for q in y]

# 3. Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Apply PCA (2 components)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# 5. Plot
plt.figure()

for label, color in zip(["Low", "High"], ["red", "green"]):
    plt.scatter(
        X_pca[[i for i in range(len(y_group)) if y_group[i] == label], 0],
        X_pca[[i for i in range(len(y_group)) if y_group[i] == label], 1],
        label=label
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA of Wine Quality Dataset")
plt.legend()
plt.grid()
plt.show()

# Variance info
print("Variance explained:", pca.explained_variance_ratio_)