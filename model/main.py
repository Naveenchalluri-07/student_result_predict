import streamlit as st
import pandas as pd
import joblib


#load trained model
model = joblib.load("model/student_predict_model.pkl")

#page configration

st.set_page_config(
    page_title ="Student_Prediction_pass or not",
    layout="centered"
)

#Appliction headding

st.title("👩‍🎓 Student Prediction details") 

st.write("Enter student details  to predict perfamence")

st.divider()



#input section 
st.subheader("Enter student details")

Name = st.text_input("Student Name", max_chars=50, placeholder="Enter student name")


#Location
Gender= st.selectbox(
    "Gender",["Male","Female"]
)

#Extracurricular
extracurricular = st.selectbox(
    "extracurricular", ['Yes','No']
)

# internet access
Internet_access= st.selectbox(
    "internet_access",["Yes","No"]
)


Studey_hours = st.number_input(
    "study_hours_per_week",
    min_value = 0,
    max_value = 30,
    value =17,
    step =1

)

Attendance_pct =st.number_input(
    "attendance_pct",
    min_value = 50,
    max_value = 100,
    value =67,
    step =100
)

Assignments_completed_pct = st.number_input(
    "assignments_completed_pct",
    min_value = 0,
    max_value = 100,
    value = 79,
    step =100
    )
Internal_marks =st.number_input(
    "internal_marks",
    min_value = 28,
    max_value = 50,
    value = 50,
    step =100
)

st.divider()


# prediection button

if st.button("Student Result ",  type = "primary"):
    if not Name.strip():
        st.warning("⚠️ Please enter your name.")
        st.stop()
    input_data = pd.DataFrame({
        "gender": [Gender],
        "study_hours_per_week": [Studey_hours],
        "attendance_pct": [Attendance_pct],
        "assignments_completed_pct": [Assignments_completed_pct],
        "internal_marks": [Internal_marks],
        "extracurricular": [extracurricular],
        "internet_access": [Internet_access]
    })

# Student Prediction

    prediction = model.predict(input_data)[0]

    st.success("Prediction completed successfully!")

    st.subheader("Student Pass/Fail Prediction")

    if prediction == 1:
        if Name =="":
            st.warning("Please enter the student name.")


        st.metric(
        
        label="Student Result",
        value=f"{Name} PASS ✅" 
        )
        st.success(f"Congratulations!{Name} your PASSED.")
    else:
        st.metric(
        label="Student Result",
        value="f{Name} FAIL ❌"
        )
        st.error(f"Beterluck next time {Name} your FAIL.")
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]
        predicted_index = list(model.classes_).index(prediction)
        confidence = probabilities[predicted_index] * 100

        st.metric(
            "Model Confidence",
            f"{confidence:.1f}%"
            )

    st.info(  
    "This is an educational Machine Learning Classification project. Predictions are not guaranteed to be accurate."
    )