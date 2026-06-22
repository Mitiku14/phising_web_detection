# Phishing Website Detection Using Machine Learning

A machine learning project that classifies websites as **legitimate** or **phishing** based on
features extracted from the URL and page HTML, with a Streamlit demo that takes a live URL
and returns an instant prediction.

## Dataset

**PhiUSIIL Phishing URL Dataset**
UCI Machine Learning Repository, dataset ID 967
Prasad, A., & Chandra, S. (2024). *PhiUSIIL: A diverse security profile empowered phishing URL
detection framework based on similarity index and incremental learning.* Computers & Security.

- 235,795 URLs total (134,850 legitimate, 100,945 phishing)
- 54 original features, extracted directly from the URL string and page HTML
  (no dependence on deprecated third-party APIs like WHOIS or PageRank)
- Loaded via the `ucimlrepo` Python package: `fetch_ucirepo(id=967)`

## Folder Structure

```
Phishing-Website-Detection/
├── data/                 (optional local copy of the dataset)
├── notebooks/
│   └── analysis.ipynb    training, evaluation, and model selection (run in Colab)
├── models/
│   ├── phishing_model.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
├── app/
│   ├── app.py            Streamlit UI
│   └── feature_extractor.py   live feature extraction from a raw URL
├── screenshots/
├── report/
├── requirements.txt
└── README.md
```

## Setup

1. Clone or download this project.
2. Create a virtual environment and install dependencies:

   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Training the Model

Open `notebooks/analysis.ipynb` in **Google Colab** (recommended — the dataset is large).
The notebook:

1. Loads the PhiUSIIL dataset via `ucimlrepo`.
2. Performs EDA, including a class-balance check and a K-Means clustering sanity check.
3. Splits the data and scales features (fit only on the training set, to avoid data leakage).
4. Trains five models: Logistic Regression, Gaussian Naive Bayes, SVM, Decision Tree, Random Forest.
5. Evaluates all five on Accuracy, Precision, Recall, F1-score, Confusion Matrix, ROC/AUC,
   and 5-fold cross-validation, prioritizing **Recall** (a missed phishing site is the costliest error).
6. Extracts Random Forest feature importances and selects a reduced subset of features that are
   realistically computable from a single live URL + one HTTP GET request.
7. Retrains the chosen model on this reduced feature subset, with a freshly fit scaler.
8. Saves `phishing_model.pkl`, `scaler.pkl`, and `feature_names.pkl`.

Download these three files from Colab and place them in your local `models/` folder.

## Running the App

```bash
cd app
streamlit run app.py
```

Paste a URL (e.g., `https://example.com`) and click **Check Website** to see the prediction.

## Limitations

- The deployed model uses a **reduced feature subset** compared to the full 54-feature research
  dataset, so that every feature can be computed live from a URL and a single HTTP request. This
  trades a small amount of accuracy for a working real-time demo.
- If a website is unreachable, taken down, or blocks automated requests, the app falls back to a
  prediction based on URL-only features, which may be less reliable.
- The model reflects phishing patterns present in the training data as of 2024 and may not capture
  newer phishing techniques that emerge afterward.
