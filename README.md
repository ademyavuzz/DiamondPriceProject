# Diamond Price Prediction

A Support Vector Regression model that predicts diamond prices from physical and quality attributes, served through a FastAPI endpoint with a web interface. The project covers the full path from raw data to a deployed prediction service: cleaning, encoding, scaling, model training, serialization and serving.

**Model performance: R2 score of 0.945 on the held out test set.**

## Dataset

The classic `diamonds` dataset, 53,940 records with nine predictive features and price as the target.

| Feature | Type | Description |
| :-- | :-- | :-- |
| `carat` | Numeric | Weight of the diamond |
| `cut` | Categorical | Cut quality, from Fair to Ideal |
| `color` | Categorical | Color grade, from J to D |
| `clarity` | Categorical | Clarity grade, from I1 to IF |
| `depth` | Numeric | Total depth percentage |
| `table` | Numeric | Width of the top relative to the widest point |
| `x`, `y`, `z` | Numeric | Length, width and depth in millimeters |
| `price` | Numeric | Target variable, price in US dollars |

## Approach

**Cleaning.** Records with a zero value in any physical dimension are dropped, since a diamond cannot have zero length, width or depth. Outliers are then removed with domain bounds: `depth` restricted to 45 to 75, `table` to 40 to 80, `y` below 30, and `z` between 2 and 30.

**Encoding.** The three ordinal quality columns are label encoded. Encoders are fitted on the training split only and applied to the test split, which avoids leaking test distribution into the transform. Each fitted encoder is kept so that the API can apply the identical mapping at inference time.

**Scaling.** Features are standardized with `StandardScaler`, fitted on the training split. SVR is distance based, so this step is required rather than optional.

**Model.** `SVR` with an RBF kernel, `C=1000` and `gamma=0.1`. The 75/25 train and test split uses a fixed random state for reproducibility.

**Serialization.** The model, the scaler and the three encoders are pickled together into `svm_model.pkl`, so the serving layer reproduces the exact training time transform pipeline.

## Serving layer

`app.py` exposes a FastAPI application with two routes:

| Method | Route | Purpose |
| :-- | :-- | :-- |
| `GET` | `/` | Renders the prediction form from `templates/index.html` |
| `POST` | `/predict` | Accepts diamond attributes as JSON and returns the predicted price |

Incoming requests are validated by a Pydantic model, then passed through the same encoder and scaler objects used during training before reaching the estimator.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"carat":0.23,"cut":"Ideal","color":"E","clarity":"SI2","depth":61.5,"table":55,"x":3.95,"y":3.98,"z":2.43}'
```

Example response:

```json
{"prediction": 377}
```

The actual listed price for this stone is 326 US dollars.

## Project structure

```
diamond-price-prediction/
    SVMRegressor.ipynb      Data cleaning, training and evaluation
    app.py                  FastAPI application
    model_test.py           Loads the pickle and predicts on test.csv
    svm_model.pkl           Serialized model, scaler and encoders
    diamonds.csv            Source dataset
    test.csv                Scaled test features
    templates/index.html    Prediction form
    requirements.txt
```

## Running locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn app:app --reload
```

The interface is served at `http://127.0.0.1:8000` and the interactive API documentation at `http://127.0.0.1:8000/docs`.

## Tech stack

Python, scikit-learn, pandas, FastAPI, Uvicorn, Jinja2.

## Author

Adem Yavuz
