# Heart Disease Detection - Web App

## Run locally
1. Open this folder in VS Code.
2. In the terminal, install dependencies: `python -m pip install -r requirements.txt`
3. Start the Flask app: `python app.py`
4. Open `http://127.0.0.1:5000` in your browser.

The app trains a Random Forest pipeline on the included dataset when it starts. It uses a stratified 80/20 train/test split and reports hold-out test accuracy. The form contains the dataset's 13 model input features.

Educational demonstration only; not for medical diagnosis or treatment decisions.
