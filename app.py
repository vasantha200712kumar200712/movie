from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
app.secret_key = "cinematch_secret_key"

# -------------------------------
# Load Dataset
# -------------------------------
try:
    movies = pd.read_csv("movies.csv")
except FileNotFoundError:
    print("movies.csv not found.")
    exit()

movies = movies.fillna("")

# Required columns
required_columns = [
    "title",
    "genre",
    "overview",
    "cast",
    "director",
    "keywords",
    "rating"
]

for col in required_columns:
    if col not in movies.columns:
        movies[col] = ""

# Convert rating to numeric
movies["rating"] = pd.to_numeric(movies["rating"], errors="coerce").fillna(0)

# -------------------------------
# Create Combined Features
# -------------------------------
movies["combined"] = (
    movies["title"].astype(str) + " " +
    movies["genre"].astype(str) + " " +
    movies["overview"].astype(str) + " " +
    movies["cast"].astype(str) + " " +
    movies["director"].astype(str) + " " +
    movies["keywords"].astype(str)
)

# -------------------------------
# ML Model
# -------------------------------
vectorizer = TfidfVectorizer(stop_words="english")
vectors = vectorizer.fit_transform(movies["combined"])
similarity = cosine_similarity(vectors)


# -------------------------------
# Recommendation Function
# -------------------------------
def recommend(movie_name, selected_genre="All"):

    movie_name = movie_name.lower().strip()

    matches = movies[
        movies["title"].str.lower().str.contains(movie_name, na=False)
    ]

    if matches.empty:
        return []

    index = matches.index[0]

    similarity_scores = list(enumerate(similarity[index]))

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )[1:8]

    recommendations = []

    for movie_index, score in similarity_scores:

        movie = movies.iloc[movie_index].to_dict()

        if (
            selected_genre == "All"
            or selected_genre.lower() in movie["genre"].lower()
        ):
            recommendations.append(movie)

    return recommendations


# -------------------------------
# Home Page
# -------------------------------
@app.route("/", methods=["GET", "POST"])
def home():

    recommendations = []
    searched_movie = ""
    selected_genre = "All"

    genres = [
        "All",
        "Action",
        "Adventure",
        "Comedy",
        "Crime",
        "Drama",
        "Fantasy",
        "Horror",
        "Romance",
        "Sci-Fi",
        "Thriller",
        "Superhero"
    ]

    trending = movies.sort_values(
        by="rating",
        ascending=False
    ).head(6).to_dict("records")

    top_rated = movies.sort_values(
        by="rating",
        ascending=False
    ).head(4).to_dict("records")

    if request.method == "POST":

        searched_movie = request.form.get("movie", "")
        selected_genre = request.form.get("genre", "All")

        recommendations = recommend(
            searched_movie,
            selected_genre
        )

    return render_template(
        "index.html",
        recommendations=recommendations,
        searched_movie=searched_movie,
        selected_genre=selected_genre,
        genres=genres,
        trending=trending,
        top_rated=top_rated
    )


# -------------------------------
# Movie Details
# -------------------------------
@app.route("/movie/<title>")
def movie_details(title):

    movie = movies[movies["title"] == title]

    if movie.empty:
        return "Movie not found"

    movie = movie.iloc[0].to_dict()

    recommendations = recommend(movie["title"])

    watchlist = session.get("watchlist", [])

    is_added = title in watchlist

    return render_template(
        "movie.html",
        movie=movie,
        recommendations=recommendations,
        is_added=is_added
    )


# -------------------------------
# Add Watchlist
# -------------------------------
@app.route("/add_watchlist/<title>")
def add_watchlist(title):

    watchlist = session.get("watchlist", [])

    if title not in watchlist:
        watchlist.append(title)

    session["watchlist"] = watchlist

    return redirect(
        url_for("movie_details", title=title)
    )


# -------------------------------
# Remove Watchlist
# -------------------------------
@app.route("/remove_watchlist/<title>")
def remove_watchlist(title):

    watchlist = session.get("watchlist", [])

    if title in watchlist:
        watchlist.remove(title)

    session["watchlist"] = watchlist

    return redirect(url_for("watchlist"))


# -------------------------------
# Watchlist Page
# -------------------------------
@app.route("/watchlist")
def watchlist():

    titles = session.get("watchlist", [])

    watchlist_movies = movies[
        movies["title"].isin(titles)
    ].to_dict("records")

    return render_template(
        "watchlist.html",
        watchlist_movies=watchlist_movies
    )


# -------------------------------
# About
# -------------------------------
@app.route("/about")
def about():
    return render_template("about.html")


# -------------------------------
# Contact
# -------------------------------
@app.route("/contact")
def contact():
    return render_template("contact.html")


# -------------------------------
# Run App
# -------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)