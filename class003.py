import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

df = pd.read_csv("Mall_Customers.csv")
# !!print(df.head())

# !!print(df.info())

# !! df.describe()

X = df[['Annual Income (k$)', 'Spending Score (1-100)']] # 2-dimension clustering
kmeans = KMeans(n_clusters=5, random_state=42) # calculate the clusters
df['Cluster'] = kmeans.fit_predict(X) # create a new column with the "predictions"
# !!print(df.head())


plt.figure(figsize=(10,5))
plt.scatter(
    df['Annual Income (k$)'],
    df['Spending Score (1-100)'],
    c=df['Cluster']
)

#plot the centroids
centroids = kmeans.cluster_centers_
plt.scatter(
    centroids[:,0],
    centroids[:,1],
    marker='X',
    s=100
)

plt.title("Customer segmentation using k-means")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
# !!print(plt.show())

X = df[['Annual Income (k$)', 'Spending Score (1-100)', 'Age']]
kmeans = KMeans(n_clusters=5, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)
# !!print(df.head())

from mpl_toolkits.mplot3d import Axes3D
fig = plt.figure(figsize=(12,8))
ax = fig.add_subplot(111, projection='3d')

# Plot clusters
ax.scatter(
    df['Annual Income (k$)'],
    df['Spending Score (1-100)'],
    df['Age'],
    c=df['Cluster'],
    cmap='viridis',
    s=60
)

# plot the centroids
centroids = kmeans.cluster_centers_
ax.scatter(
    centroids[:,0],
    centroids[:,1],
    centroids[:,2],
    marker='X',
    s=100,
    c='red',
    label = 'Centroids'
)

ax.set_title("3D Customer segmentation using k-means")
ax.set_xlabel('Annual Income (k$)')
ax.set_ylabel('Spending Score (1-100)')
ax.set_zlabel('Age')

plt.legend()
# !!print(plt.show())


X = df[['Spending Score (1-100)','Age']]

kmeans = KMeans(n_clusters=5,random_state=42)
df['Cluster']=kmeans.fit_predict(X)

plt.figure(figsize=(12,8))
plt.scatter(
    df['Spending Score (1-100)'],
    df['Age'],
    c=df['Cluster']
)
centroids = kmeans.cluster_centers_
plt.scatter(
    centroids[:,0],
    centroids[:,1],
    marker='X',
    s=100
)

plt.title("Customer segmentation using k-means")
plt.xlabel("Spending Score (1-100)")
plt.ylabel("Age")

print(plt.show())