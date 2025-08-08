import streamlit as st
import joblib
import requests

# 1. Page Config (sabse pehla)
st.set_page_config(page_title="🎬 Sentiment Analysis of Movie Reviews", layout="wide")

# 2. Load ML model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

OMDB_API_KEY = "4efdc3fe"

def search_movie_titles(query):
    """OMDb API se movie suggestions laao."""
    if not query:
        return []
    url = f"http://www.omdbapi.com/?s={query}&apikey={OMDB_API_KEY}"
    response = requests.get(url).json()
    if response.get("Search"):
        return [movie["Title"] for movie in response["Search"]]
    return []

def get_movie_details(title):
    """OMDb API se movie ki details laao."""
    url = f"http://www.omdbapi.com/?t={title}&apikey={OMDB_API_KEY}"
    response = requests.get(url).json()
    if response.get("Response") == "True":
        return response
    return None

# 3. Initialize session state for selected movie and history
if "selected_movie" not in st.session_state:
    st.session_state.selected_movie = None
if "history" not in st.session_state:
    st.session_state.history = []

st.title("🎬 Sentiment Analysis of Movie Reviews")

# 4. Movie title input with autocomplete suggestions
movie_query = st.text_input("Type movie name to search:")

selected_movie = None
if movie_query:
    suggestions = search_movie_titles(movie_query)
    if suggestions:
        selected_movie = st.selectbox("Select a movie from suggestions:", suggestions)
        st.session_state.selected_movie = selected_movie
    else:
        st.write("No movies found for this query.")

# 5. Show selected movie details if available
if st.session_state.selected_movie:
    details = get_movie_details(st.session_state.selected_movie)
    if details:
        st.image(details.get("Poster"), width=250)
        st.markdown(f"**Title:** {details.get('Title')}")
        st.markdown(f"**Year:** {details.get('Year')}")
        st.markdown(f"**Genre:** {details.get('Genre')}")
        st.markdown(f"**IMDb Rating:** {details.get('imdbRating')}")
        st.markdown(f"**Plot:** {details.get('Plot')}")

    # 6. Review input for selected movie
    review_text = st.text_area(f"Write your review for '{st.session_state.selected_movie}':", height=150, key="review_input")

    # 7. Analyze button
    if st.button("Analyze Sentiment"):
        if review_text.strip():
            # Prepare input and predict sentiment
            vector = vectorizer.transform([review_text])
            prediction = model.predict(vector)[0]
            sentiment_label = "😊 Positive" if prediction == 1 else "😞 Negative"

            # Show result
            st.markdown(f"### Sentiment: {sentiment_label}")

            # Save to history
            st.session_state.history.append({
                "movie": st.session_state.selected_movie,
                "sentiment": sentiment_label,
                "review": review_text
            })

        else:
            st.warning("Please write a review before analyzing.")

# 8. Show recent history of analyses
if st.session_state.history:
    st.markdown("---")
    st.markdown("### 📜 Recent Analyses")
    for entry in reversed(st.session_state.history[-5:]):
        st.markdown(f"**{entry['movie']}** — {entry['sentiment']}")
        st.markdown(f"Review: {entry['review']}")
        st.markdown("---")
