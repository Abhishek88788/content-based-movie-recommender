import streamlit as st
import pickle
import requests
import os



# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="centered"
)

# --------------------------------------------------
# TMDB API KEY
# --------------------------------------------------
API_KEY = os.getenv("TMDB_API_KEY")

# --------------------------------------------------
# Load Pickle Files
# --------------------------------------------------
@st.cache_data
def load_data():
    movies = pickle.load(open("movies.pkl", "rb"))
    similarity = pickle.load(open("similarity.pkl", "rb"))
    return movies, similarity

movies, similarity = load_data()

# --------------------------------------------------
# Fetch Movie Poster
# --------------------------------------------------
@st.cache_data
def fetch_poster(movie_id):
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}"
        response = requests.get(url, timeout=5)

        if response.status_code != 200:
            return None

        data = response.json()
        poster_path = data.get("poster_path")

        if poster_path:
            return f"https://image.tmdb.org/t/p/w500/{poster_path}"
        return None

    except requests.exceptions.RequestException:
        return None

# --------------------------------------------------
# Recommendation Logic
# --------------------------------------------------
def recommend(movie):
    movie_index = movies[movies["title"] == movie].index[0]
    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommendations = []
    for i in movies_list:
        movie_id = int(movies.iloc[i[0]].movie_id)
        title = movies.iloc[i[0]].title
        recommendations.append((movie_id, title))

    return recommendations

# --------------------------------------------------
# UI
# --------------------------------------------------
st.markdown(
    "<h1 style='text-align:center;'>🎬 Movie Recommender System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;color:gray;'>Content-based recommendation using NLP & cosine similarity</p>",
    unsafe_allow_html=True
)

selected_movie = st.selectbox(
    "🎥 Select a movie",
    movies["title"].values
)

if st.button("✨ Show Recommendations"):
    with st.spinner("Finding similar movies..."):
        recommendations = recommend(selected_movie)

    st.markdown("### 🍿 Top 5 Recommended Movies")

    cols = st.columns(5)

    for col, (movie_id, title) in zip(cols, recommendations):
        poster = fetch_poster(movie_id)
        with col:
            if poster:
                st.image(poster, width=150)   # ✅ NO DEPRECATED PARAM
            else:
                st.write("Poster not available")
            st.caption(title)

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown(
    "<hr><p style='text-align:center;'>Built with ❤️ using Streamlit, Pickle & TMDB API</p>",
    unsafe_allow_html=True
)
