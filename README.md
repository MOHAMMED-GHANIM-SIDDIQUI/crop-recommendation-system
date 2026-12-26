<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/crop-dark.svg"><img src="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/crop-light.svg" width="100%" alt="Crop Recommender. Suggests a crop from soil and weather values."></picture>

# Crop Recommendation System

A Streamlit app that suggests a suitable crop based on soil nutrients and weather conditions. The inputs are nitrogen, phosphorus, potassium, temperature, humidity, pH and rainfall.

## How it works

```mermaid
flowchart LR
    A["N, P, K, temperature, humidity, pH, rainfall"] --> B["MinMax scaler"]
    B --> C["Standard scaler"]
    C --> D["Crop model"]
    D --> E["Crop label mapping"]
    E --> F["Streamlit result"]
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

To run the tests, set `PYTHONPATH=src` and run `pytest -q`.

## Project structure

```text
crop-recommendation-system/
|-- app.py                  # Streamlit entrypoint
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- models/
|   |-- model.pkl
|   |-- minmaxscaler.pkl
|   `-- standscaler.pkl
|-- src/
|   `-- crop_recommender/
|       |-- app.py          # UI orchestration
|       |-- config.py       # model paths, input ranges, crop labels
|       `-- predictor.py    # artifact loading and prediction logic
|-- tests/
|   `-- test_predictor.py
`-- .github/workflows/ci.yml
```

## Limitations

- This is a learning project and should not be used for real farming decisions.
- The training notebook, dataset source and model metrics are not included yet.
- The model and scalers are pickle files. Only load pickle files from sources you trust.
