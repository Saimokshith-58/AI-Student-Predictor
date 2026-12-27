# AI Student Predictor

Machine Learning project to predict student academic performance (`G3`, 0–20 scale) using Python, scikit-learn, and Streamlit.

## Project Structure

```text
AI-Student-Predictor/
├── requirements.txt
└── AI-Student-Predictor/
    ├── app/
    │   └── app.py              # Streamlit web app (prediction form, history, feature importance)
    ├── data/
    │   └── student-mat.csv     # Student dataset (semicolon-separated)
    ├── models/
    │   ├── preprocessor.pkl    # Fitted ColumnTransformer pipeline
    │   └── student_model.pkl   # Trained RandomForestRegressor
    ├── explore.py              # Data exploration and study time charts
    └── preprocess.py           # Preprocessing, Linear Regression vs Random Forest training
```

## Setup & Run

```bash
pip install -r requirements.txt
cd AI-Student-Predictor
streamlit run app/app.py
```

## Re-train Model

```bash
cd AI-Student-Predictor
python preprocess.py
```
