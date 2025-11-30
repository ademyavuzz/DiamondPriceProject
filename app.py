#kutuphaneleri import ettik.
#python temelli bir web framework dur.
from fastapi import FastAPI, Request, Response
from pydantic import BaseModel
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
import pandas as pd
import pickle

app = FastAPI()

#Templates
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

with open("svm_model.pkl", "rb") as file:
    saved_data = pickle.load(file)
    model = saved_data["model"]
    scaler  = saved_data["scaler"]
    encoders = saved_data["encoders"]

@app.get("/")
async def test():
       return Response("Hello World")

class DiamondFeatures(BaseModel):
    carat: float
    cut: str
    color: str
    clarity: str
    depth: float
    table: float
    x: float
    y: float
    z: float


@app.post("/predict")
async def predict(features: DiamondFeatures):
    input_data = pd.DataFrame([features.model_dump()])

    #encoding
    for col in ["cut", "color", "clarity"]:
        input_data[col] = encoders[col].transform(input_data[col])

    #standardization
    data_scaled = scaler.transform(input_data)

    #prediction
    predcition = model.predict(data_scaled)
    return {"prediction": int(predcition[0])}