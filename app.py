from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("model.pkl")

# Load HTML file
with open("index.html", "r") as f:
    html_content = f.read()

@app.get("/", response_class=HTMLResponse)
def home():
    return html_content

@app.get("/predict")
def predict(income: float, score: float):
    data = np.array([[income, score]])
    cluster = model.predict(data)[0]
    return {"cluster": int(cluster)}
