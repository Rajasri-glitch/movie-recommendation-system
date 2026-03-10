import streamlit as st
import pickle
import pandas as pd

# Load model
with open("model/movie_recommender.pkl", "rb") as f:
    model = pickle.load(f)

similarity_df = model["similarity_matrix"]
movie_list = model["movie_list"]

def recommend_movies(movie_name, num_recommendations=5):

    similar_scores = similarity_df[movie_name]

    similar_movies = similar_scores.sort_values(
        ascending=False
    )

    return similar_movies.iloc[1:num_recommendations+1]

st.title("Movie Recommendation System")

movie_name = st.selectbox(
    "Select a movie",
    movie_list
)

if st.button("Recommend"):

    recommendations = recommend_movies(movie_name)

    st.write("Recommended Movies:")

    for movie in recommendations.index:
        st.write(movie)