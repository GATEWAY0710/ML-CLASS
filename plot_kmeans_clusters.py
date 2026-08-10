import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans

# =====================================================================
# 1. Loading a Real Dataset from Scikit-Learn (The Iris Dataset)
# =====================================================================
# Instead of dummy simulated data, we will use a famous real dataset: 
# The Iris Flower Dataset. It contains measurements for 150 iris flowers 
# from 3 different species (Setosa, Versicolor, and Virginica).
#
# Each flower has 4 measurements (features):
#   - Sepal Length
#   - Sepal Width
#   - Petal Length
#   - Petal Width
#
# We want to see if our K-Means model can group the flowers into 3 clusters 
# based only on these physical measurements, without knowing their real names!
iris = load_iris()
X = iris.data  # The measurements (150 rows, 4 columns)
true_species = iris.target # The actual species names (0, 1, or 2) for reference

# =====================================================================
# 2. Creating and Training a Full K-Means Model
# =====================================================================
# We set up scikit-learn's KMeans model to find 3 groups (clusters).
# - n_clusters=3 because we know there are 3 species of Iris.
# - init='k-means++' to start the flags in smart locations.
# - random_state=42 to make sure the randomness is identical on every run.
kmeans_model = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=42)

# Train the model to find the best cluster centers
kmeans_model.fit(X)

# Assign a cluster label (0, 1, or 2) to each flower
predicted_clusters = kmeans_model.predict(X)

# Get the final centroid coordinates (in 4-dimensional space!)
centroids = kmeans_model.cluster_centers_

# =====================================================================
# 3. Visualizing the Clusters (Scatter Plot of Petal Measurements)
# =====================================================================
# Since humans can't see in 4 dimensions, we will choose 2 measurements 
# to plot: Petal Length (index 2) vs Petal Width (index 3). These two 
# show the difference between species very clearly!
fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)

# Scatter plot of the flowers, colored by their predicted cluster
# - X[:, 2] is Petal Length (x-axis)
# - X[:, 3] is Petal Width (y-axis)
# - c=predicted_clusters tells matplotlib to color them by K-Means groups
scatter = ax.scatter(
    X[:, 2], 
    X[:, 3], 
    c=predicted_clusters, 
    cmap='viridis', 
    s=60, 
    alpha=0.8, 
    edgecolors='black', 
    linewidth=0.5
)

# Plot the cluster centers (centroids)
# Since centroids are in 4D, we extract their Petal Length (index 2) 
# and Petal Width (index 3) to show them on the 2D plot.
ax.scatter(
    centroids[:, 2], 
    centroids[:, 3], 
    marker='X', 
    s=250, 
    c='red', 
    edgecolors='black', 
    linewidth=1.5, 
    label='Centroids'
)

# Customizing plot visuals for a premium, clean look
ax.set_title("K-Means Clustering on Iris Flower Dataset (Petal Features)", fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel("Petal Length (cm)", fontsize=12)
ax.set_ylabel("Petal Width (cm)", fontsize=12)
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(fontsize=10, loc='best')

import os

# Save the figure as a high-resolution PNG image in the same directory as this script
script_dir = os.path.dirname(os.path.abspath(__file__))
output_image_path = os.path.join(script_dir, "iris_kmeans_plot.png")
fig.savefig(output_image_path, dpi=300)
# plt.close(fig)

print(f"--- K-Means Model Trained and Clustered Successfully! ---")
print(f"Plot saved to: {output_image_path}")
