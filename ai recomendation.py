
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample dataset of movies with genres
data = {
    'Movie': ['The Matrix', 'Titanic', 'John Wick', 'Avengers', 'The Notebook'],
    'Genre': ['Action Sci-Fi', 'Romance Drama', 'Action Thriller', 'Action Sci-Fi Superhero', 'Romance Drama']
}

# Create a DataFrame
df = pd.DataFrame(data)

# Convert genres to numerical features using TF-IDF
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(df['Genre'])

# Compute cosine similarity matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Function to get movie recommendations
def recommend(movie_title, df, cosine_sim):
    if movie_title not in df['Movie'].values:
        return "Movie not found."
    
    # Get index of the given movie
    idx = df[df['Movie'] == movie_title].index[0]

    # Get similarity scores
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort by similarity
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Get top 3 similar movies (excluding itself)
    sim_scores = sim_scores[1:4]

    # Get movie names
    recommended = [df.iloc[i[0]]['Movie'] for i in sim_scores]
    return recommended

# Example usage
user_likes = 'Titanic'
print(f"Because you liked '{user_likes}', you may also like:")
print(recommend(user_likes, df, cosine_sim))