"""Experiment 8: K-Means and Hierarchical Clustering on Mall Customers."""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram

# Keep Mall_Customers.csv in the current working directory.
df = pd.read_csv("Mall_Customers.csv")
print(df.head())
print("Missing values:\n", df.isnull().sum())

# Unsupervised learning: use features only; there is no target y.
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]
X_scaled = StandardScaler().fit_transform(X)

# Elbow method.
inertias = []
for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    inertias.append(model.inertia_)

plt.plot(range(1, 11), inertias, marker="o")
plt.xlabel("Number of clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

# K-Means with five clusters.
k = 5
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)

plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans_labels)
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    color="red", marker="X", s=200, label="Centroids"
)
plt.xlabel("Annual Income (scaled)")
plt.ylabel("Spending Score (scaled)")
plt.title("K-Means Clustering")
plt.legend()
plt.show()

# Agglomerative hierarchical clustering.
hierarchical = AgglomerativeClustering(
    n_clusters=k, linkage="ward"
)
hierarchical_labels = hierarchical.fit_predict(X_scaled)

plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=hierarchical_labels)
plt.xlabel("Annual Income (scaled)")
plt.ylabel("Spending Score (scaled)")
plt.title("Hierarchical Clustering")
plt.show()

# Dendrogram.
linked = linkage(X_scaled, method="ward")
plt.figure(figsize=(12, 5))
dendrogram(linked)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Customers")
plt.ylabel("Distance")
plt.show()

print("K-Means silhouette score:", silhouette_score(X_scaled, kmeans_labels))
print(
    "Hierarchical silhouette score:",
    silhouette_score(X_scaled, hierarchical_labels)
)
print("\nK-Means cluster sizes:\n", pd.Series(kmeans_labels).value_counts())
print(
    "\nHierarchical cluster sizes:\n",
    pd.Series(hierarchical_labels).value_counts()
)
