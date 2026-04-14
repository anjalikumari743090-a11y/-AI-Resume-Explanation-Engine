import streamlit as st
from utils import extract_text, predict_role, ats_score, generate_report

st.set_page_config(page_title="AI Resume ATS System", layout="wide")

st.title("🧠 AI Resume Explanation Engine ")

st.write("Upload your resume PDF for AI analysis")

# Upload file
resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

if resume_file:

    # Extract text
    text = extract_text(resume_file)

    # ML predictions
    role = predict_role(text)
    score = ats_score(text)

    # Explanation
    report = generate_report(text, role)

    st.divider()

    # ATS Score
    st.subheader("📊 ATS SCORE")
    st.success(f"{score}%")

    # Predicted role
    st.subheader("🎯 Predicted Job Role")
    st.info(role)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("💪 Strengths")
        st.write(report["strengths"])

        st.subheader("📌 Summary")
        st.write(report["summary"])

        st.subheader("🧠 Skills Detected")
        st.write(report["skills"])

    with col2:
        st.subheader("⚠ Weaknesses")
        st.write(report["weaknesses"])

        st.subheader("💡 Suggestions")
        st.write(report["suggestions"])

    st.success("Analysis completed using ML + NLP 🚀")