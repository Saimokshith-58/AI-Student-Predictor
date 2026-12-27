from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# Locate project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load trained model and preprocessor
model = joblib.load(BASE_DIR / "models" / "student_model.pkl")
preprocessor = joblib.load(BASE_DIR / "models" / "preprocessor.pkl")

st.set_page_config(
    page_title="AI Student Predictor",
    page_icon="🎓",
    layout="wide",
)

# Initialize prediction history
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# Friendly label mappings
SCHOOL_LABELS = {"GP": "GP (Gabriel Pereira)", "MS": "MS (Mousinho da Silveira)"}
SEX_LABELS = {"F": "Female", "M": "Male"}
ADDRESS_LABELS = {"U": "Urban", "R": "Rural"}
FAMSIZE_LABELS = {"GT3": "Greater than 3", "LE3": "3 or fewer"}
PSTATUS_LABELS = {"T": "Living together", "A": "Living apart"}

st.title("🎓 AI Student Performance Predictor")
st.write("Enter student details to estimate their final grade (0–20 scale).")
st.info("This is an educational prediction tool based on historical student data.")

with st.form("student_form"):
    st.subheader("1. Personal Information")
    col1, col2, col3 = st.columns(3)

    with col1:
        school = st.selectbox("School", list(SCHOOL_LABELS), format_func=SCHOOL_LABELS.get)
        sex = st.selectbox("Sex", list(SEX_LABELS), format_func=SEX_LABELS.get)
        age = st.number_input("Age", 15, 22, 18)

    with col2:
        address = st.selectbox("Address", list(ADDRESS_LABELS), format_func=ADDRESS_LABELS.get)
        famsize = st.selectbox("Family Size", list(FAMSIZE_LABELS), format_func=FAMSIZE_LABELS.get)
        Pstatus = st.selectbox("Parents' Status", list(PSTATUS_LABELS), format_func=PSTATUS_LABELS.get)

    with col3:
        Medu = st.selectbox("Mother's Education (0=none, 4=higher)", [0, 1, 2, 3, 4])
        Fedu = st.selectbox("Father's Education (0=none, 4=higher)", [0, 1, 2, 3, 4])
        guardian = st.selectbox("Guardian", ["mother", "father", "other"])

    st.subheader("2. Family and School Information")
    col1, col2 = st.columns(2)

    with col1:
        Mjob = st.selectbox("Mother's Job", ["teacher", "health", "services", "at_home", "other"])
        Fjob = st.selectbox("Father's Job", ["teacher", "health", "services", "at_home", "other"])
        reason = st.selectbox("Reason for Choosing School", ["home", "reputation", "course", "other"])
        traveltime = st.selectbox("Travel Time (1=<15m, 4=>1h)", [1, 2, 3, 4])

    with col2:
        schoolsup = st.selectbox("School Support", ["yes", "no"])
        famsup = st.selectbox("Family Support", ["yes", "no"])
        paid = st.selectbox("Extra Paid Classes", ["yes", "no"])
        higher = st.selectbox("Wants Higher Education", ["yes", "no"])

    st.subheader("3. Study Habits and Lifestyle")
    col1, col2, col3 = st.columns(3)

    with col1:
        studytime = st.selectbox("Weekly Study Time (1=<2h, 4=>10h)", [1, 2, 3, 4])
        failures = st.selectbox("Past Class Failures", [0, 1, 2, 3])
        absences = st.number_input("Absences", 0, 100, 0)

    with col2:
        activities = st.selectbox("Extracurricular Activities", ["yes", "no"])
        nursery = st.selectbox("Attended Nursery", ["yes", "no"])
        internet = st.selectbox("Internet Access", ["yes", "no"])

    with col3:
        romantic = st.selectbox("Romantic Relationship", ["yes", "no"])
        famrel = st.slider("Family Relationship Quality", 1, 5, 3)
        freetime = st.slider("Free Time", 1, 5, 3)

    st.subheader("4. Daily Lifestyle")
    col1, col2, col3 = st.columns(3)

    with col1:
        goout = st.slider("Going Out", 1, 5, 3)
        Dalc = st.slider("Workday Alcohol Consumption", 1, 5, 1)

    with col2:
        Walc = st.slider("Weekend Alcohol Consumption", 1, 5, 1)
        health = st.slider("Current Health", 1, 5, 3)

    with col3:
        st.caption("Grades are estimated on a 0–20 scale.")

    submitted = st.form_submit_button("Predict Final Grade")


if submitted:
    student = pd.DataFrame([{
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Medu": Medu,
        "Fedu": Fedu,
        "Mjob": Mjob,
        "Fjob": Fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": Dalc,
        "Walc": Walc,
        "health": health,
        "absences": absences,
    }])

    processed_student = preprocessor.transform(student)
    prediction = float(model.predict(processed_student)[0])

    st.session_state.prediction_history.append({
        "Study Time": studytime,
        "Failures": failures,
        "Absences": absences,
        "Predicted Grade": round(prediction, 2),
    })

    st.success("Prediction completed!")
    st.metric("Estimated Final Grade", f"{prediction:.2f} / 20")

    if prediction >= 15:
        st.write("Strong estimated performance.")
    elif prediction >= 10:
        st.write("Moderate estimated performance.")
    else:
        st.write("Additional academic support may be useful.")

    st.caption("This is an educational estimate, not a guaranteed result.")

# Prediction history table, chart, and CSV export
if st.session_state.prediction_history:
    st.divider()
    st.subheader("Prediction History")
    history_df = pd.DataFrame(st.session_state.prediction_history)
    col_table, col_chart = st.columns([3, 2])
    with col_table:
        st.dataframe(history_df, use_container_width=True)
    with col_chart:
        st.bar_chart(history_df["Predicted Grade"])
    st.download_button(
        "Download History as CSV",
        data=history_df.to_csv(index=False).encode("utf-8"),
        file_name="student_prediction_history.csv",
        mime="text/csv",
    )

# Feature importance visualization
if hasattr(model, "feature_importances_") and hasattr(preprocessor, "get_feature_names_out"):
    st.divider()
    st.subheader("Top 10 Factors Influencing Final Grade")
    feature_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in preprocessor.get_feature_names_out()
    ]
    importance_df = (
        pd.DataFrame({
            "Feature": feature_names,
            "Importance": model.feature_importances_,
        })
        .sort_values("Importance", ascending=False)
        .head(10)
        .set_index("Feature")
    )
    st.bar_chart(importance_df)
