import numpy as np
from sklearn.datasets import make_blobs
# We import the scikit-learn K-Means model directly!
from sklearn.cluster import KMeans

# =====================================================================
# 1. Generating Dummy Data (Creating our Playground)
# =====================================================================
# Imagine we are going to create a virtual playground with 100 kids.
# We want to group them into 3 clear clusters (groups) so we can test our game.
#
# make_blobs is like a magic wand that drops kids in 3 separate groups/blobs 
# on the playground grid so they are already slightly clumped.
#
# X will be the coordinates of our 100 kids (their X and Y positions on the grid).
# true_labels tells us which of the 3 groups they actually belong to (for reference).
X, true_labels = make_blobs(
    n_samples=100,      # We want 100 kids on the playground
    centers=3,          # We want them to form 3 clear clusters/groups
    cluster_std=1.0,    # How spread out each group is (like how far kids stand from their group center)
    random_state=42     # A magic seed to make sure the playground looks the same every time we run it
)

print("--- Step 1: Playground Created! ---")
print(f"We have {X.shape[0]} kids on the playground.")
print("Each kid has a coordinate (X, Y) like this:")
print(X[:5]) # Show coordinates of the first 5 kids
print("=====================================================================\n")

# =====================================================================
# 2. Setting up our K-Means Robot (Directly from Scikit-Learn)
# =====================================================================
# We create an instance of the standard KMeans model from scikit-learn.
#
# We set up the rules for the model:
kmeans_robot = KMeans(
    n_clusters=3,        # We want the model to find 3 teams/clusters
    init='k-means++',    # Use K-Means++ to place starting flags far apart
    n_init=10,           # Play the game 10 times and choose the best one
    max_iter=300,        # Don't run the flag-moving game for more than 300 rounds
    tol=1e-4,            # Stop early if flags move less than this tiny amount
    random_state=42      # A magic seed to keep the random choices identical every run
)

print("--- Step 2: K-Means Robot Ready! ---")
print(f"Robot configured to find {kmeans_robot.n_clusters} clusters.")
print("=====================================================================\n")

# =====================================================================
# 3. Training the Model (Playing the Game)
# =====================================================================
# The .fit() command starts the flag-placing game on the coordinates of our kids (X).
# The robot runs the K-Means++ loop in the background.
kmeans_robot.fit(X)

print("--- Step 3: Game Finished! ---")
# The final flag positions are stored in .cluster_centers_
print("The robot placed the 3 team flags (centroids) at these coordinates:")
print(kmeans_robot.cluster_centers_)
print("=====================================================================\n")

# =====================================================================
# 4. Predicting Team Assignments (Inference)
# =====================================================================
# We use .predict() to get the assigned team number (0, 1, or 2) for each kid.
assigned_labels = kmeans_robot.predict(X)

print("--- Step 4: Assigned Teams ---")
print("Here are the teams assigned to the first 10 kids:")
print(assigned_labels[:10])
print("\nAnd here are the actual groups they belonged to originally:")
print(true_labels[:10])
print("=====================================================================\n")

# Let's say a new kid arrives at coordinates (0.0, 0.0)
new_kid = np.array([[3.5, 6.0]])
predicted_team = kmeans_robot.predict(new_kid)
print(f"A new kid arrives at coordinates (0.0, 0.0).")
print(f"The robot measures the distances to the flags and assigns the new kid to Team: {predicted_team[0]}")
print("=====================================================================")
