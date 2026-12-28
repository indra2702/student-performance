import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(
    page_title="student marks prediction",
    page_icon="👨🏻‍🎓",
    layout="wide"
)

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "student_performance_model_v2.pkl"
    try:
        return joblib.load(model_path)
    except Exception:
        np.random.seed(42)
        n = 200
        df = pd.DataFrame({
            "Attendance": np.random.randint(45, 101, n),
            "Study_Hours": np.random.randint(1, 9, n),
            "Previous_Marks": np.random.randint(35, 96, n),
            "Assignment_Score": np.random.randint(30, 101, n),
            "Sleep_Hours": np.random.uniform(4, 10, n),
            "Revision_Hours": np.random.uniform(0, 5, n),
            "Class_Participation": np.random.uniform(1, 11, n),
            "Internet_Access": np.random.choice(["Yes", "No"], n),
            "Extracurricular": np.random.choice(["Yes", "No"], n),
            "Stress_Level": np.random.choice(["Low", "Medium", "High"], n),
        })
        internet_effect = df["Internet_Access"].map({"Yes": 2, "No": -1})
        activity_effect = df["Extracurricular"].map({"Yes": 1, "No": 0})
        stress_effect = df["Stress_Level"].map({"Low": 3, "Medium": 0, "High": -3})
        noise = np.random.normal(0, 5, n)

        y = np.clip(
            0.15 * df["Attendance"]
            + 2.5 * df["Study_Hours"]
            + 0.60 * df["Previous_Marks"]
            + 0.15 * df["Assignment_Score"]
            + 2.0 * df["Revision_Hours"]
            + 0.7 * df["Class_Participation"]
            + 1.0 * df["Sleep_Hours"]
            + internet_effect + activity_effect + stress_effect + noise,
            0, 100
        )

        num_cols = ["Attendance", "Study_Hours", "Previous_Marks", "Assignment_Score", "Sleep_Hours", "Revision_Hours", "Class_Participation"]
        cat_cols = ["Internet_Access", "Extracurricular", "Stress_Level"]

        preprocessor = ColumnTransformer([
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)
        ])
        fallback_model = Pipeline([("preprocessor", preprocessor), ("model", RandomForestRegressor(random_state=42))])
        fallback_model.fit(df, y)
        return fallback_model

model = load_model()

st.title("👨🏻‍🎓 student marks prediction")
st.subheader("Predicting Student Final Marks")

st.write(
    "Analyze student information and estimate academic performance "
    "using a trained Machine Learning model."
)
st.info(
    "Educational demonstration project using a synthetic dataset. "
    "Predictions are estimates, not guaranteed academic outcomes."
)

st.divider()

st.header("Enter Student Information")

with st.form("student_prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        attendance = st.number_input("Attendance (%)", 0, 100, 85)
        study_hours = st.number_input("Study Hours per Day", 0, 24, 4)
        previous_marks = st.number_input("Previous Marks", 0, 100, 70)
        assignment_score = st.number_input("Assignment Score", 0, 100, 80)
        sleep_hours = st.number_input("Sleep Hours", 0, 24, 7)

    with col2:
        revision_hours = st.number_input("Revision Hours", 0, 24, 2)
        participation = st.number_input("Class Participation (1-10)", 1, 10, 8)
        internet_access = st.selectbox("Internet Access", ["Yes", "No"])
        extracurricular = st.selectbox("Extracurricular Activity", ["Yes", "No"])
        stress_level = st.selectbox("Stress Level", ["Low", "Medium", "High"])

    submitted = st.form_submit_button("Predict Student Performance")

if submitted:
    new_student = pd.DataFrame([{
        "Attendance": attendance,
        "Study_Hours": study_hours,
        "Previous_Marks": previous_marks,
        "Assignment_Score": assignment_score,
        "Sleep_Hours": sleep_hours,
        "Revision_Hours": revision_hours,
        "Class_Participation": participation,
        "Internet_Access": internet_access,
        "Extracurricular": extracurricular,
        "Stress_Level": stress_level
    }])

    prediction = float(model.predict(new_student)[0])

    st.divider()
    st.header("Prediction Results")
    st.metric("Estimated Final Marks", f"{prediction:.2f}")

    if prediction >= 85:
        category = "Excellent"
    elif prediction >= 70:
        category = "Good"
    elif prediction >= 50:
        category = "Average"
    else:
        category = "Needs Improvement"

    st.success(f"Illustrative Performance Category: {category}")
    st.caption(
        "This category is based on example thresholds, "
        "not a separate trained classification model."
    )

    suggestions = []
    if attendance < 75:
        suggestions.append("Improve attendance.")
    if study_hours < 2:
        suggestions.append("Increase daily study time.")
    if revision_hours < 1:
        suggestions.append("Practice regular revision.")
    if stress_level == "High":
        suggestions.append("Consider appropriate stress support.")
    if sleep_hours < 6:
        suggestions.append("Improve sleep routine.")

    st.subheader("Student Recommendations")
    if suggestions:
        for suggestion in suggestions:
            st.warning(suggestion)
    else:
        st.success("Maintain your current study routine.")

    st.subheader("Student Information Summary")
    st.dataframe(new_student, use_container_width=True)

    report = new_student.copy()
    report["Predicted_Final_Marks"] = prediction
    report["Illustrative_category"] = category
    report["Suggestions"] = ", ".join(suggestions) if suggestions else "Maintain current routine"

    st.download_button(
        label="Download Student Report",
        data=report.to_csv(index=False),
        file_name="student_prediction_report.csv",
        mime="text/csv"
    )

    st.divider()
    st.caption("Student Performance Analytics | Machine Learning Project")
