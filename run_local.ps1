# Starts the FastAPI scoring service (port 8001) and the Streamlit dashboard (port 8502).
# Venv lives in a short path because Windows cannot load LightGBM's DLL from very long paths.
$py = "$env:USERPROFILE\venvs\upi-fraud\Scripts\python.exe"
Set-Location $PSScriptRoot
if (-not (Test-Path "artifacts\models.joblib")) { & $py -m fraud.train }
Start-Process $py -ArgumentList "-m uvicorn api.main:app --port 8001" -WorkingDirectory $PSScriptRoot
$env:FRAUD_API_URL = "http://localhost:8001"
& $py -m streamlit run app/dashboard.py --server.port 8502
