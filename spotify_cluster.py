import os
import pandas as pd
import requests
import streamlit as st
from spotipy.oauth2 import SpotifyOAuth
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import plotly.express as px

# ======================
#   AUTHENTICATION
# ======================

os.environ["OAUTHLIB_INSECURE_TRANSPORT"] = "1"

auth = SpotifyOAuth(
    client_id="c71c69d260c34465b6dc0e1c90122822",
    client_secret="061af4e1663b40e2b8a2517027d0024c",
    redirect_uri="http://127.0.0.1:8501/",
    scope="user-library-read playlist-read-private",
    cache_path=None,
    show_dialog=True
)

token_info = auth.get_access_token(as_dict=False)

if not token_info:
    st.error("Authentication failed. Please log in to Spotify.")
    st.stop()

access_token = token_info
headers = {"Authorization": f"Bearer {access_token}"}


# ======================
#   FETCH SONG DATA
# ======================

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


def get_playlist_tracks(pid):
    """Fetch songs from a specific playlist."""
    url = f"https://api.spotify.com/v1/playlists/{pid}/tracks"
    r = requests.get(url, headers=headers)
    if r.status_code != 200:
        st.error(f"Spotify error: {r.status_code}")
        return pd.DataFrame()

    data = r.json()
    tracks = []
    for item in data["items"]:
        track = item["track"]
        if not track:
            continue
        tracks.append({
            "id": track["id"],
            "name": track["name"],
            "artist": track["artists"][0]["name"],
            "popularity": track["popularity"],
            "duration_ms": track["duration_ms"],
            "explicit": 1 if track["explicit"] else 0,
        })
    return pd.DataFrame(tracks)


# ======================
#   SYNTHETIC FEATURES
# ======================

def enrich_features(df):
    """
    Generate approximate synthetic audio features
    to simulate real Spotify audio analysis values.
    """
    df["energy"] = df["popularity"] / 100
    df["danceability"] = 1 - df["explicit"] * 0.5
    df["valence"] = (df["duration_ms"] % 200000) / 200000
    df["tempo"] = df["duration_ms"] / 1000
    df["loudness"] = df["popularity"] * -0.2
    return df


# ======================
#   CLUSTERING
# ======================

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


# ======================
#   CLUSTER SUMMARIES
# ======================

def summarize_clusters(df):
    """Generate short textual summaries for each cluster."""
    summaries = []
    for c in sorted(df["cluster"].unique()):
        group = df[df["cluster"] == c]
        avg = group[["energy", "danceability", "valence", "tempo"]].mean()

        desc = []
        if avg["energy"] > 0.6:
            desc.append("energetic")
        else:
            desc.append("calm")

        if avg["danceability"] > 0.7:
            desc.append("danceable")

        if avg["valence"] < 0.4:
            desc.append("emotional")

        if avg["tempo"] > df["tempo"].mean():
            desc.append("fast-paced")

        summaries.append(f"Cluster {c}: {' & '.join(desc)} ({len(group)} songs)")
    return summaries


# ======================
#   STREAMLIT UI
# ======================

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
