import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

df = pd.read_csv("data/Mall_Customers.csv")

# ---- EDA ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(df["Age"], kde=True, ax=axes[0], color="#4C72B0")
axes[0].set_title("Age Distribution")
sns.histplot(df["Annual_Income_k"], kde=True, ax=axes[1], color="#55A868")
axes[1].set_title("Annual Income Distribution (k$)")
sns.histplot(df["Spending_Score"], kde=True, ax=axes[2], color="#C44E52")
axes[2].set_title("Spending Score Distribution")
plt.tight_layout()
plt.savefig("images/eda_distributions.png")
plt.close()

# ---- Feature scaling ----
X = df[["Annual_Income_k", "Spending_Score"]].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---- Elbow method ----
inertias = []
sil_scores = []
K_range = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(list(K_range), inertias, marker="o", color="#4C72B0")
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of clusters (k)")
axes[0].set_ylabel("Inertia")

axes[1].plot(list(K_range), sil_scores, marker="o", color="#C44E52")
axes[1].set_title("Silhouette Score by k")
axes[1].set_xlabel("Number of clusters (k)")
axes[1].set_ylabel("Silhouette Score")
plt.tight_layout()
plt.savefig("images/elbow_silhouette.png")
plt.close()

best_k = list(K_range)[int(np.argmax(sil_scores))]
print(f"Best k by silhouette score: {best_k}")

# ---- Final clustering ----
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)
final_sil = silhouette_score(X_scaled, df["Cluster"])
print(f"Final silhouette score: {final_sil:.3f}")

# ---- Cluster visualization ----
plt.figure(figsize=(8, 6))
palette = sns.color_palette("Set2", best_k)
sns.scatterplot(
    data=df, x="Annual_Income_k", y="Spending_Score",
    hue="Cluster", palette=palette, s=70, alpha=0.85
)
centers = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(centers[:, 0], centers[:, 1], c="black", s=200, marker="X", label="Centroids")
plt.title("Customer Segments (K-Means Clustering)")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.tight_layout()
plt.savefig("images/customer_segments.png")
plt.close()

# ---- Cluster profile summary ----
profile = df.groupby("Cluster")[["Age", "Annual_Income_k", "Spending_Score"]].mean().round(1)
profile["Count"] = df["Cluster"].value_counts().sort_index()
profile.to_csv("data/cluster_profiles.csv")
print("\nCluster profiles:\n", profile)

df.to_csv("data/segmented_customers.csv", index=False)
print("\nSaved segmented_customers.csv and cluster_profiles.csv")
