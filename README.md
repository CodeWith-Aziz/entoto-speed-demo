# Entoto–Kality speed study demo

A Streamlit app for exploring the shallow random-forest model trained on the 2,086-point Entoto-to-Kality GPS recording.

## Important limitation

The held-out test scores were close to a median-speed baseline (MAE about 3.44 m/s and R² about 0.03). This is an educational demonstration, not a reliable speed predictor or safe-speed recommendation.

## Run locally (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py train_model.py
py -m streamlit run app.py
```

To retrain, place `Entoto_to_Kality_190119.csv` inside the `data` folder. The raw GPS CSV is omitted from the deployment bundle; the app only needs `model.pkl` and the pinned dependencies.

## Streamlit Community Cloud

1. Put the app files in a GitHub repository. Keep the raw GPS CSV out of the repository unless you explicitly want to share it.
2. In Streamlit Community Cloud, create an app from that repository and choose `app.py` as the entrypoint.
3. In Advanced settings, choose Python 3.14 to match the environment that created `model.pkl`.

The dependency versions are pinned to help keep the pickle compatible. If you retrain after changing the source data, commit the newly generated `model.pkl` as well.
