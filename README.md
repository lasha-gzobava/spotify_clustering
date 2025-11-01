

# Activity Project 2 — Spotify Song Clustering

## Overview

This project connects to the Spotify API to fetch songs from a selected playlist or from the user's liked songs.
It then generates synthetic audio features (since Spotify's `/audio-features` endpoint is now deprecated), applies the K-Means clustering algorithm to group similar songs, and visualizes the clusters in an interactive 2D scatter plot using Plotly and Streamlit.

The project demonstrates:

* Integration with Spotify’s API using OAuth 2.0
* Feature engineering and normalization
* Unsupervised clustering with K-Means
* Dimensionality reduction using PCA
* Interactive visualization with Plotly Express

---

## Code Explanation

### Authentication

The application authenticates with Spotify using the `spotipy` library and the `SpotifyOAuth` class.
This performs an OAuth 2.0 login flow that allows secure access to the user’s playlists and liked songs.

```python
# ---- AUTH ----
os.environ["OAUTHLIB_INSECURE_TRANSPORT"] = "1"

auth = SpotifyOAuth(
    client_id="c71c69d260c34465b6dc0e1c90122822",
    client_secret="061af4e1663b40e2b8a2517027d0024c",
    redirect_uri="http://127.0.0.1:8501/",
    scope="user-library-read playlist-read-private",
    cache_path=None,
    show_dialog=True
)
```

The scopes `user-library-read` and `playlist-read-private` provide permission to read both the user’s saved songs and private playlists.

After successful login, an access token is returned and used in the authorization headers for API requests.

```python
token_info = auth.get_access_token(as_dict=False)

if not token_info:
    st.error("Authentication failed. Please log in to Spotify.")
    st.stop()

access_token = token_info
headers = {"Authorization": f"Bearer {access_token}"}


```

---

### Fetching Playlist Data

Tracks are fetched either from the user’s liked songs (`/v1/me/tracks`) or from a selected playlist (`/v1/playlists/{id}/tracks`).
For each song, relevant metadata is extracted and stored in a Pandas DataFrame.

```python
def get_user_tracks(limit=50):
    """Fetch user's liked songs."""
    url = "https://api.spotify.com/v1/me/tracks"
    r = requests.get(url, headers=headers, params={"limit": limit})
    if r.status_code != 200:
        st.error(f"Spotify error: {r.status_code}")
        return pd.DataFrame()

    data = r.json()
    tracks = []
    for item in data["items"]:
        track = item["track"]
        tracks.append({
            "id": track["id"],
            "name": track["name"],
            "artist": track["artists"][0]["name"],
            "popularity": track["popularity"],
            "duration_ms": track["duration_ms"],
            "explicit": 1 if track["explicit"] else 0,
        })
    return pd.DataFrame(tracks)
```

This process is repeated for both liked songs and playlist tracks, returning all collected information in tabular form.

---

### Audio Feature Generation

Since the Spotify `/audio-features` endpoint is deprecated, the program generates synthetic features that mimic the real values.
Each feature is derived using combinations of existing metadata (duration, popularity, explicitness) and randomized variation.

```python
    df["energy"] = df["popularity"] / 100
    df["danceability"] = 1 - df["explicit"] * 0.5
    df["valence"] = (df["duration_ms"] % 200000) / 200000
    df["tempo"] = df["duration_ms"] / 1000
    df["loudness"] = df["popularity"] * -0.2
    return df
```

#### Feature Logic Summary
Those are not real audio features, but the synthetic ones are designed to reflect plausible relationships:
* **Energy** – correlated with popularity (more popular songs tend to be more energetic)
* **Danceability** – inversely related to explicit content (explicit songs may be less dancable)
* **Valence** – derived from duration (shorter songs may be more upbeat)
* **Tempo** – proportional to duration (longer songs may have slower tempos)
* **Loudness** – negatively correlated with popularity (more popular songs may be mastered louder)

Again it's not ideal, but with amount of data it can still yield interesting clustering results.
As tests shows even with small playlists of 10-20 songs, distinct clusters can emerge, which is exactly the goal of this exercise.


---

### Clustering

Once all synthetic features are generated, the program applies **K-Means clustering** to group songs that share similar feature patterns.
Before clustering, all features are standardized using `StandardScaler` to ensure that each contributes equally to distance calculations.

Dimensionality reduction via **PCA** (Principal Component Analysis) is used to project the high-dimensional data into a 2D space for visualization.

```python
def cluster_songs(df, k=4):
    """Cluster songs using K-Means and project to 2D for visualization."""
    features = ["danceability", "energy", "valence", "tempo", "loudness"]
    X = df[features]

    # Normalize feature scales
    X_scaled = StandardScaler().fit_transform(X)

    # Run K-Means clustering
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_scaled)

    # Reduce dimensions for visualization
    pca = PCA(n_components=2)
    df[["x", "y"]] = pca.fit_transform(X_scaled)

    return df

```

This is standard built-in clustering approach, where K-Means identifies `k` centroids in the feature space and assigns each song to the nearest centroid.

---

### Visualization

After clustering, the results are visualized with **Plotly Express**.
Each song is represented as a point in a 2D scatter plot, positioned based on its PCA-transformed coordinates (`x` and `y`).
Songs that share similar attributes (energy, valence, tempo, etc.) appear closer together on the chart.

```python

st.title("Spotify Song Cluster Visualizer")

# Fetch available playlists
st.subheader("Select a Playlist")
pls_req = requests.get("https://api.spotify.com/v1/me/playlists", headers=headers)
pls = pls_req.json().get("items", [])
playlist_map = {p["name"]: p["id"] for p in pls}
selected = st.selectbox("Choose a playlist", list(playlist_map.keys()) + ["Liked Songs"])

# Main action button
if st.button("Fetch and Cluster Songs"):
    with st.spinner("Fetching tracks..."):
        if selected == "Liked Songs":
            tracks = get_user_tracks(50)
        else:
            tracks = get_playlist_tracks(playlist_map[selected])

    if not tracks.empty:
        st.success(f"Fetched {len(tracks)} songs from {selected}")

        # Enrich with synthetic features and cluster
        tracks = enrich_features(tracks)
        clustered = cluster_songs(tracks, k=4)

        # Display clustered data
        st.subheader("Clustered Songs")
        st.dataframe(clustered[["name", "artist", "cluster"]])

        # Plot interactive cluster visualization
        fig = px.scatter(
            clustered,
            x="x", y="y",
            color="cluster",
            hover_name="name",
            hover_data={"artist": True, "energy": ':.2f', "danceability": ':.2f', "valence": ':.2f', "tempo": ':.1f'},
            title="Synthetic Song Clusters (K-Means)",
            template="plotly_dark",
            width=900,
            height=600
        )
        fig.update_traces(marker=dict(size=10, line=dict(width=0.5, color='white')))
        st.plotly_chart(fig, use_container_width=True)

        # Display textual insights
        st.subheader("Cluster Insights")
        for summary in summarize_clusters(clustered):
            st.markdown(f"- {summary}")

        # Average cluster metrics
        st.markdown("---")
        st.markdown("### Cluster Feature Averages")
        avg_features = clustered.groupby("cluster")[["danceability", "energy", "valence", "tempo", "loudness"]].mean()
        st.dataframe(avg_features.round(3))

        st.info("Interpretation: Clusters group songs with similar mood and energy levels.")
    else:
        st.error("No songs found. Try another playlist.")



```
This section of the code implements the main user interface and logic for the “Spotify Song Cluster Visualizer” Streamlit application. It allows the user to select one of their Spotify playlists or their liked songs, fetches the corresponding tracks from the Spotify API, processes them to extract or generate features, and performs clustering analysis to group similar songs.

The code begins by setting the application title and then retrieves the user’s playlists using the Spotify Web API. It presents the playlists in a dropdown menu (st.selectbox), giving the user the option to select either a specific playlist or their “Liked Songs.”

When the user clicks the “Fetch and Cluster Songs” button, the application:

* Fetches track data from Spotify, depending on the user’s selection.

* Enriches the retrieved data with additional numerical features relevant for clustering.

* Applies a clustering algorithm (for example, K-Means with k=4) to group songs based on their musical characteristics such as energy, danceability, valence, tempo, and loudness.

After clustering, the application:

* Displays a dataframe showing each song’s name, artist, and assigned cluster.

* Generates an interactive scatter plot using Plotly to visualize the clusters in two dimensions, where each color represents a different cluster.

* Produces textual summaries of the clusters to help interpret the results.

* Shows a table of average feature values per cluster for comparison.


---

## Output and Interpretation

Each run produces:

1. A DataFrame showing all songs with their assigned clusters and computed features.
2. An interactive scatter plot illustrating how the songs are grouped based on feature similarity.
3. Text summaries describing the characteristics of each cluster (energy level, danceability, tempo, etc.).

Higher-energy and high-tempo clusters typically represent upbeat or electronic music, while lower-energy and higher-acoustic clusters represent calmer, acoustic, or instrumental tracks.

---

## Dependencies

* Python 3.10+
* `spotipy`
* `pandas`
* `scikit-learn`
* `plotly`
* `streamlit`
* `requests`


