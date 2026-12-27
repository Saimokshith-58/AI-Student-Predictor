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

# Initialize session state
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# Simple preset values for quick demo
PRESETS = {
    "Good Student": {"age": 17, "absences": 2, "failures": 0, "studytime": 4, "goout": 2, "health": 5},
    "Average Student": {"age": 17, "absences": 6, "failures": 0, "studytime": 2, "goout": 3, "health": 4},
    "Needs Support": {"age": 18, "absences": 22, "failures": 2, "studytime": 1, "goout": 5, "health": 2},
}

# Set default values in session state
for key, val in PRESETS["Average Student"].items():
    if f"input_{key}" not in st.session_state:
        st.session_state[f"input_{key}"] = val

# Friendly label mappings
STUDYTIME_LABELS = {
    1: "Less than 2 hours",
    2: "2 to 5 hours",
    3: "5 to 10 hours",
    4: "More than 10 hours",
}
SCHOOL_LABELS = {"GP": "GP (Gabriel Pereira)", "MS": "MS (Mousinho da Silveira)"}
SEX_LABELS = {"F": "Female", "M": "Male"}
ADDRESS_LABELS = {"U": "Urban", "R": "Rural"}
FAMSIZE_LABELS = {"GT3": "Greater than 3", "LE3": "3 or fewer"}
PSTATUS_LABELS = {"T": "Living together", "A": "Living apart"}

st.title("🎓 AI Student Performance Predictor")
st.write("Answer 6 simple questions to estimate your final grade.")

# Quick demo preset buttons
st.caption("Quick demo presets:")
pcol1, pcol2, pcol3, _ = st.columns([1, 1, 1, 3])
for col, (preset_name, preset_vals) in zip([pcol1, pcol2, pcol3], PRESETS.items()):
    if col.button(preset_name, use_container_width=True):
        for k, v in preset_vals.items():
            st.session_state[f"input_{k}"] = v
        st.rerun()

with st.form("student_form"):
    st.subheader("Quick Details (6 Simple Questions)")
    col1, col2 = st.columns(2)

    with col1:
        absences = st.number_input(
            "How many days were you absent?",
            min_value=0, max_value=100,
            key="input_absences",
        )
        failures = st.selectbox(
            "How many subjects/classes did you fail before?",
            [0, 1, 2, 3],
            key="input_failures",
        )
        studytime = st.selectbox(
            "How many hours do you study per week?",
            list(STUDYTIME_LABELS),
            format_func=STUDYTIME_LABELS.get,
            key="input_studytime",
        )

    with col2:
        goout = st.slider(
            "How often do you hang out with friends? (1 = Rarely, 5 = Very often)",
            1, 5,
            key="input_goout",
        )
        health = st.slider(
            "How is your health right now? (1 = Very bad, 5 = Very good)",
            1, 5,
            key="input_health",
        )
        age = st.number_input(
            "How old are you?",
            min_value=15, max_value=22,
            key="input_age",
        )

    with st.expander("Advanced Options (Optional — default values are already set)"):
        st.caption("Personal & Family Information")
        a1, a2, a3 = st.columns(3)
        with a1:
            school = st.selectbox("School", list(SCHOOL_LABELS), format_func=SCHOOL_LABELS.get, index=0)
            sex = st.selectbox("Sex", list(SEX_LABELS), format_func=SEX_LABELS.get, index=0)
            address = st.selectbox("Address", list(ADDRESS_LABELS), format_func=ADDRESS_LABELS.get, index=0)
            famsize = st.selectbox("Family Size", list(FAMSIZE_LABELS), format_func=FAMSIZE_LABELS.get, index=0)
        with a2:
            Pstatus = st.selectbox("Parents' Status", list(PSTATUS_LABELS), format_func=PSTATUS_LABELS.get, index=0)
            Medu = st.selectbox("Mother's Education (0=none, 4=higher)", [0, 1, 2, 3, 4], index=2)
            Fedu = st.selectbox("Father's Education (0=none, 4=higher)", [0, 1, 2, 3, 4], index=2)
            guardian = st.selectbox("Guardian", ["mother", "father", "other"], index=0)
        with a3:
            Mjob = st.selectbox("Mother's Job", ["teacher", "health", "services", "at_home", "other"], index=4)
            Fjob = st.selectbox("Father's Job", ["teacher", "health", "services", "at_home", "other"], index=4)
            reason = st.selectbox("Reason for Choosing School", ["home", "reputation", "course", "other"], index=2)
            traveltime = st.selectbox("Travel Time (1=<15m, 4=>1h)", [1, 2, 3, 4], index=0)

        st.caption("School Support & Lifestyle")
        b1, b2, b3 = st.columns(3)
        with b1:
            schoolsup = st.selectbox("School Support", ["yes", "no"], index=1)
            famsup = st.selectbox("Family Support", ["yes", "no"], index=0)
            paid = st.selectbox("Extra Paid Classes", ["yes", "no"], index=1)
            higher = st.selectbox("Wants Higher Education", ["yes", "no"], index=0)
        with b2:
            activities = st.selectbox("Extracurricular Activities", ["yes", "no"], index=0)
            nursery = st.selectbox("Attended Nursery", ["yes", "no"], index=0)
            internet = st.selectbox("Internet Access", ["yes", "no"], index=0)
            romantic = st.selectbox("Romantic Relationship", ["yes", "no"], index=1)
        with b3:
            famrel = st.slider("Family Relationship Quality", 1, 5, 4)
            freetime = st.slider("Free Time", 1, 5, 3)
            Dalc = st.slider("Workday Alcohol Consumption", 1, 5, 1)
            Walc = st.slider("Weekend Alcohol Consumption", 1, 5, 1)

    submitted = st.form_submit_button("Predict Final Grade", type="primary")


def get_advice_tips(absences_val, failures_val, studytime_val, goout_val, health_val):
    tips = []
    if absences_val >= 10:
        tips.append("Try to attend more classes regularly — absences have the biggest impact on the final grade.")
    if failures_val >= 1:
        tips.append("Revising previous weak topics and asking for help early can reduce future failures.")
    if studytime_val <= 1:
        tips.append("Increasing your weekly study time above 2 hours may help improve your score.")
    if goout_val >= 4:
        tips.append("Balancing hang-out time with focused study sessions can boost performance.")
    if health_val <= 2:
        tips.append("Take care of your health and rest well — good health supports better focus.")
    if not tips:
        tips.append("Great habits! Keep up your consistent attendance and study routine.")
    return tips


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
    percentage = (prediction / 20.0) * 100.0

    if prediction >= 15:
        level = "Strong"
    elif prediction >= 10:
        level = "Moderate"
    else:
        level = "Needs Support"

    st.session_state.prediction_history.append({
        "Age": age,
        "Absences": absences,
        "Failures": failures,
        "Study Time": STUDYTIME_LABELS[studytime],
        "Grade (/20)": round(prediction, 2),
        "Percentage": f"{percentage:.1f}%",
        "Level": level,
    })

    st.success("Prediction completed!")
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated Final Grade", f"{prediction:.2f} / 20")
    m2.metric("Percentage", f"{percentage:.1f}%")
    m3.metric("Performance Level", level)

    st.subheader("Simple Advice Tips")
    for tip in get_advice_tips(absences, failures, studytime, goout, health):
        st.write(f"- {tip}")

    st.caption("This is an educational estimate based on historical student data, not a guaranteed result.")

# Prediction history table, chart, CSV export, and Clear History
if st.session_state.prediction_history:
    st.divider()
    st.subheader("Prediction History")
    history_df = pd.DataFrame(st.session_state.prediction_history)
    col_table, col_chart = st.columns([3, 2])
    with col_table:
        st.dataframe(history_df, use_container_width=True)
    with col_chart:
        st.bar_chart(history_df["Grade (/20)"])

    btn_col1, btn_col2, _ = st.columns([1.2, 1, 3])
    btn_col1.download_button(
        "Download History as CSV",
        data=history_df.to_csv(index=False).encode("utf-8"),
        file_name="student_prediction_history.csv",
        mime="text/csv",
        use_container_width=True,
    )
    if btn_col2.button("Clear History", use_container_width=True):
        st.session_state.prediction_history = []
        st.rerun()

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
