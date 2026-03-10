import pandas as pd
import numpy as np
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# Load datasets
movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

# Merge datasets
data = pd.merge(ratings, movies, on="movieId")

# Create user-movie matrix
user_movie_matrix = data.pivot_table(
    index="userId",
    columns="title",
    values="rating"
)

# Replace NaN with 0
user_movie_matrix = user_movie_matrix.fillna(0)

# Compute similarity
movie_similarity = cosine_similarity(user_movie_matrix.T)

similarity_df = pd.DataFrame(
    movie_similarity,
    index=user_movie_matrix.columns,
    columns=user_movie_matrix.columns
)

# Recommendation function
def recommend_movies(movie_name, similarity_df, num_recommendations=5):

    if movie_name not in similarity_df.columns:
        return "Movie not found in dataset"

    similar_scores = similarity_df[movie_name]

    similar_movies = similar_scores.sort_values(
        ascending=False
    )

    return similar_movies.iloc[1:num_recommendations+1]


# Save model components
model_data = {
    "similarity_matrix": similarity_df,
    "movie_list": similarity_df.columns.tolist()
}
import os
import pickle

os.makedirs("model", exist_ok=True)


with open("model/movie_recommender.pkl", "wb") as f:
    pickle.dump(model_data, f)

print("Model saved successfully!")