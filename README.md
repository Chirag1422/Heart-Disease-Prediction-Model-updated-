# ❤️ Heart Disease Detection — Machine Learning Web App

<p align="center">
  A Machine Learning based web application that predicts the likelihood of heart disease using patient health-related input features.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Framework-Flask-black?logo=flask" />
  <img src="https://img.shields.io/badge/ML-Random%20Forest-green" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

## 📌 About The Project

Heart Disease Detection is a web-based Machine Learning project developed using Python and Flask.

The application uses a Random Forest classification pipeline trained on the included dataset to estimate the likelihood of heart disease based on 13 input features.

## ✨ Features

- User-friendly web interface
- Random Forest classification model
- Data preprocessing pipeline
- Stratified 80/20 train-test split
- Hold-out test accuracy reporting
- Real-time prediction through a web form

## 🛠️ Tech Stack

- **Language:** Python
- **Web Framework:** Flask
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Frontend:** HTML, CSS

## 📂 Project Structure

```text
heart-disease-webapp/
│
├── app.py
├── requirements.txt
├── README.md
│
├── dataset/
│   └── dataset.csv
│
├── images/
│   ├── feature_distribution.png
│   ├── heatmap.png
│   ├── knn_accuracy.png
│   └── target_distribution.png
│
├── reports/
│   └── project_documentation.docx
│
├── src/
│   └── model.py
│
├── static/
│   └── style.css
│
└── templates/
    └── index.html
```

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/Chirag1422/Heart-Disease-Prediction-Model.git
```

**2. Open the project folder**

```bash
cd Heart-Disease-Prediction-Model
```

**3. Install dependencies**

```bash
python -m pip install -r requirements.txt
```

**4. Run the application**

```bash
python app.py
```

**5. Open in browser**

```text
http://127.0.0.1:5000
```

## 🧠 Machine Learning Workflow

1. Dataset loading
2. Data preprocessing
3. Feature selection
4. Train-test splitting
5. Random Forest model training
6. Model evaluation
7. Prediction through Flask web application

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes only. It is not a medical diagnostic tool and should not be used for medical decisions.

## 👨‍💻 Author

**Chirag Kaushik**

