import fitz
import joblib
import numpy as np

# Load model
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# -------------------------
# Extract PDF text
# -------------------------
def extract_text(pdf_file):
    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text.lower()

# -------------------------
# Predict Job Role
# -------------------------
def predict_role(text):
    vec = vectorizer.transform([text])
    return model.predict(vec)[0]

# -------------------------
# ATS Score (STABLE ML VERSION)
# -------------------------
def ats_score(text):
    vec = vectorizer.transform([text])
    
    probs = model.predict_proba(vec)[0]
    score = max(probs) * 100
    
    return round(score, 2)

# -------------------------
# Skill Extraction
# -------------------------
SKILLS = [
    "python","java","sql","machine learning","deep learning",
    "flask","django","react","node","aws","docker",
    "excel","power bi","javascript"
]

def extract_skills(text):
    return [skill for skill in SKILLS if skill in text]

# -------------------------
# Explanation Engine
# -------------------------
def generate_report(text, role):

    skills = extract_skills(text)

    missing = []
    suggestions = []

    if "aws" not in skills:
        missing.append("AWS Cloud")
        suggestions.append("Learn AWS fundamentals")

    if "docker" not in skills:
        missing.append("Docker")
        suggestions.append("Learn Docker for deployment")

    if "kubernetes" not in text:
        missing.append("Kubernetes")
        suggestions.append("Learn Kubernetes basics")

    if len(skills) < 4:
        suggestions.append("Add more technical skills in resume")

    return {
        "skills": skills,
        "strengths": skills[:3],
        "weaknesses": missing,
        "suggestions": suggestions,
        "summary": f"Candidate is best suited for {role}"
    }