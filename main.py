import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
df=pd.read_csv("data.csv")
print(df.head())
features = ['danceability', 'energy', 'valence', 'tempo', 'loudness']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
knn = NearestNeighbors(
    n_neighbors=11,
    metric='cosine'
)
knn.fit(X_scaled)

def recommend(song_name, df, knn, X_scaled, top_n=11):

    if song_name not in df['name'].values:
        return "Song not found in dataset."

    idx = df[df['name'] == song_name].index[0]

    distances, indices = knn.kneighbors([X_scaled[idx]])

    song_indices = indices[0][1:top_n+1]
    return df['name'].iloc[song_indices]

print(recommend("Shape of You", df, knn, X_scaled))

