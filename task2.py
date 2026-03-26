import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 1. Load dataset
df = pd.read_csv(r"C:\Users\gagan\OneDrive\Desktop\Internship\Day_41\Mall_Customers.csv")

# 2. Select features
X = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]

# 3. Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Apply PCA (no fixed components)
pca = PCA()
pca.fit(X_scaled)

# 5. Cumulative Explained Variance
cum_var = pca.explained_variance_ratio_.cumsum()

# 6. Plot Scree Plot
plt.plot(range(1, len(cum_var)+1), cum_var, marker='o')
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Scree Plot")
plt.grid()
plt.show()

# 7. Find components for 95% variance
for i, val in enumerate(cum_var):
    if val >= 0.95:
        print("Components needed for 95% variance:", i+1)
        break