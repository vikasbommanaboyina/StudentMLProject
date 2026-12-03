
import streamlit as st

from src.pipeline.predict_pipeline import (
    PredictPipeline,
    CustomData
)


st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)


st.title("🎓 Student Performance Predictor")

st.write(
    "Enter student details to estimate their Mathematics score."
)


with st.form("student_prediction_form"):

    st.subheader("Student Information")

    gender = st.selectbox(
        "Gender",
        ["female", "male"]
    )

    race_ethnicity = st.selectbox(
        "Race / Ethnicity",
        [
            "group A",
            "group B",
            "group C",
            "group D",
            "group E"
        ]
    )

    parental_level_of_education = st.selectbox(
        "Parental Level of Education",
        [
            "associate's degree",
            "bachelor's degree",
            "high school",
            "master's degree",
            "some college",
            "some high school"
        ]
    )

    lunch = st.selectbox(
        "Lunch Type",
        [
            "free/reduced",
            "standard"
        ]
    )

    test_preparation_course = st.selectbox(
        "Test Preparation Course",
        [
            "none",
            "completed"
        ]
    )

    st.subheader("Examination Scores")

    reading_score = st.number_input(
        "Reading Score",
        min_value=0,
        max_value=100,
        value=50
    )

    writing_score = st.number_input(
        "Writing Score",
        min_value=0,
        max_value=100,
        value=50
    )

    submitted = st.form_submit_button(
        "Predict Mathematics Score"
    )


if submitted:

    try:

        # Create student data object
        student_data = CustomData(
            gender=gender,
            race_ethnicity=race_ethnicity,
            parental_level_of_education=(
                parental_level_of_education
            ),
            lunch=lunch,
            test_preparation_course=(
                test_preparation_course
            ),
            reading_score=reading_score,
            writing_score=writing_score
        )

        # Convert inputs into DataFrame
        student_df = (
            student_data.get_data_as_data_frame()
        )

        # Generate prediction
        prediction_pipeline = PredictPipeline()

        prediction = prediction_pipeline.predict(
            student_df
        )

        predicted_score = float(prediction[0])

        st.success(
            f"Predicted Mathematics Score: {predicted_score:.2f} / 100"
        )

        st.caption(
            "This is a model-based estimate, not a guaranteed examination result."
        )

    except Exception as e:

        st.error(f"Prediction error: {e}")
