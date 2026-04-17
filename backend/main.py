import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "data", "products.csv")

df = pd.read_csv(csv_path)
df["features"] = df["name"] + " " + df["category"] + " " + df["description"]

vectorizer = TfidfVectorizer(stop_words='english')
vectors = vectorizer.fit_transform(df["features"])
similarity_matrix = cosine_similarity(vectors)

def get_similar_products1(product_id, top_n=5):
    idx = df.index[df["id"] == product_id][0]
    scores = list(enumerate(similarity_matrix[idx]))
    
    # Sort by similarity score
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    
    # Skip itself
    scores = scores[1:top_n+1]
    
    product_indices = [i[0] for i in scores]
    return df.iloc[product_indices].to_dict(orient="records")
