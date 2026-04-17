from fastapi import FastAPI
from main import get_similar_products1

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

@app.get("/")
def home():
    return {"message": "API is running 🚀"}

@app.get("/recommendations/{product_id}")
def get_recommendations(product_id: int, top_n: int = 5):
    """Get similar product recommendations"""
    recommendations = get_similar_products1(product_id, top_n)
    return {"product_id": product_id, "recommendations": recommendations}


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)