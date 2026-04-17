import pandas as pd
import os
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class Recommender:
    def __init__(self, data_path=None):
        if data_path is None:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            data_path = os.path.join(script_dir, "data", "products.csv")
        self.data_path = data_path
        self.df = None
        self.vectorizer = None
        self.vectors = None
        self.similarity_matrix = None

        self._load_data()
        self._prepare_features()
        self._vectorize()
        self._compute_similarity()

    # -----------------------------
    # Step 1: Load Data
    # -----------------------------
    def _load_data(self):
        if not os.path.exists(self.data_path):
            raise FileNotFoundError("Dataset not found")
        
        self.df = pd.read_csv(self.data_path)

    # -----------------------------
    # Step 2: Feature Engineering
    # -----------------------------
    def _prepare_features(self):
        self.df["features"] = (
            self.df["name"].fillna("") + " " +
            self.df["category"].fillna("") + " " +
            self.df["description"].fillna("")
        )

    # -----------------------------
    # Step 3: Vectorization
    # -----------------------------
    def _vectorize(self):
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.vectors = self.vectorizer.fit_transform(self.df["features"])

    # -----------------------------
    # Step 4: Similarity Calculation
    # -----------------------------
    def _compute_similarity(self):
        self.similarity_matrix = cosine_similarity(self.vectors)

    # -----------------------------
    # Step 5: Get Recommendations
    # -----------------------------
    def get_similar_products(self, product_id: int, top_n: int = 5):
        if product_id not in self.df["id"].values:
            return []

        idx = self.df.index[self.df["id"] == product_id][0]

        scores = list(enumerate(self.similarity_matrix[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)

        # Skip the product itself
        scores = scores[1:top_n + 1]

        product_indices = [i[0] for i in scores]

        return self.df.iloc[product_indices][
            ["id", "name", "category", "description"]
        ].to_dict(orient="records")

    # -----------------------------
    # Step 6: Save Model (Optional)
    # -----------------------------
    def save_model(self, path="backend/models/vectorizer.pkl"):
        with open(path, "wb") as f:
            pickle.dump(self.vectorizer, f)

    # -----------------------------
    # Step 7: Load Model (Optional)
    # -----------------------------
    def load_model(self, path="backend/models/vectorizer.pkl"):
        if os.path.exists(path):
            with open(path, "rb") as f:
                self.vectorizer = pickle.load(f)

                
                
                return self.df.iloc[product_indices][
    ["id", "name", "category", "description", "image"]
].to_dict(orient="records")