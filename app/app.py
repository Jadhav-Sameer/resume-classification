import streamlit as st
import pickle
import pandas as pd
import pdfplumber
import docx
import re
import zipfile
import tempfile
import os

# =============================
# Load Model
# =============================
model = pickle.load(open(r"models\resume_classifier.pkl", "rb"))
label_encoder = pickle.load(open(r"models\label_encoder.pkl", "rb"))

# =============================
# Text Extraction
# =============================

def extract_text_from_pdf(file):
    text = ""
    try:
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
    except:
        return ""
    return text


def extract_text_from_docx(file):
    try:
        document = docx.Document(file)
        text = "\n".join([para.text for para in document.paragraphs])
        return text
    except:
        return ""


# =============================
# ZIP Extraction
# =============================

def extract_zip(uploaded_zip):
    temp_dir = tempfile.mkdtemp()

    with zipfile.ZipFile(uploaded_zip, 'r') as zip_ref:
        zip_ref.extractall(temp_dir)

    files = []

    for root, dirs, filenames in os.walk(temp_dir):
        for file in filenames:
            if file.lower().endswith((".pdf", ".docx")) and not file.startswith("~$"):
                files.append(os.path.join(root, file))

    return files


# =============================
# Skill Extraction
# =============================

skill_list = [
    "python", "java", "sql", "machine learning",
    "deep learning", "excel", "finance",
    "analysis", "power bi", "tableau"
]


def extract_skills(text):
    text_lower = text.lower()
    found_skills = [skill for skill in skill_list if skill in text_lower]
    return ", ".join(found_skills) if found_skills else "Not Found"


def extract_experience(text):
    exp_pattern = re.findall(r"(\\d+)\\+?\\s*(years|yrs)", text.lower())
    if exp_pattern:
        return exp_pattern[0][0] + " Years"
    return "Not Mentioned"


# =============================
# Feature Engineering
# =============================

def create_features(text):

    resume_length = len(text.split())

    noun_count = len(re.findall(r"\\b[A-Z][a-z]+\\b", text))

    verb_count = len(re.findall(
        r"\\b(is|are|was|were|worked|developed|managed|led|created|built)\\b",
        text.lower()
    ))

    skills_text = extract_skills(text).lower()

    skill_count = sum(skills_text.count(skill) for skill in skill_list)

    return pd.DataFrame([{
        "nv_text": text,
        "resume_length": resume_length,
        "noun_count": noun_count,
        "verb_count": verb_count,
        "skills": skills_text,
        "skill_count": skill_count
    }])


# =============================
# Streamlit UI
# =============================

st.set_page_config(page_title="Resume Classification", layout="wide")

st.title("📄 Resume Classification")

st.write("Upload resumes (PDF, DOCX, or ZIP containing resumes)")

uploaded_files = st.file_uploader(
    "Upload Resumes",
    type=["pdf", "docx", "zip"],
    accept_multiple_files=True
)


# =============================
# Prediction
# =============================

if uploaded_files:

    results = []

    for uploaded_file in uploaded_files:

        # ================= ZIP =================

        if uploaded_file.name.lower().endswith(".zip"):

            extracted_files = extract_zip(uploaded_file)

            for file_path in extracted_files:

                text = ""

                if file_path.lower().endswith(".pdf"):
                    text = extract_text_from_pdf(file_path)

                elif file_path.lower().endswith(".docx"):
                    with open(file_path, "rb") as f:
                        text = extract_text_from_docx(f)

                text = re.sub(r"\\s+", " ", text).strip()

                if text == "":
                    continue

                input_df = create_features(text)

                prediction = model.predict(input_df)

                scores = model.decision_function(input_df)

                predicted_category = label_encoder.inverse_transform(prediction)[0]

                confidence = float(max(scores[0]))

                experience = extract_experience(text)

                skills = extract_skills(text)

                results.append({
                    "File Name": os.path.basename(file_path),
                    "Predicted Category": predicted_category,
                    "Confidence Score": round(confidence, 3),
                    "Experience": experience,
                    "Skills": skills
                })

        # ================= SINGLE FILE =================

        else:

            if uploaded_file.name.lower().endswith(".pdf"):
                text = extract_text_from_pdf(uploaded_file)

            elif uploaded_file.name.lower().endswith(".docx"):
                text = extract_text_from_docx(uploaded_file)

            else:
                text = ""

            text = re.sub(r"\\s+", " ", text).strip()

            if text == "":
                continue

            input_df = create_features(text)

            prediction = model.predict(input_df)

            scores = model.decision_function(input_df)

            predicted_category = label_encoder.inverse_transform(prediction)[0]

            confidence = float(max(scores[0]))

            experience = extract_experience(text)

            skills = extract_skills(text)

            results.append({
                "File Name": uploaded_file.name,
                "Predicted Category": predicted_category,
                "Confidence Score": round(confidence, 3),
                "Experience": experience,
                "Skills": skills
            })


    if results:

        results_df = pd.DataFrame(results)

        results_df = results_df.sort_values(
            by="Confidence Score",
            ascending=False
        ).reset_index(drop=True)

        st.success("✅ Classification Completed")

        st.dataframe(results_df, use_container_width=True)

        st.subheader("🏆 Top Candidate")

        top_candidate = results_df.iloc[0]

        st.write("File:", top_candidate["File Name"])
        st.write("Category:", top_candidate["Predicted Category"])
        st.write("Confidence:", top_candidate["Confidence Score"])
        st.write("Skills:", top_candidate["Skills"])

        csv = results_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Results CSV",
            csv,
            "resume_classification_results.csv",
            "text/csv"
        )

    else:
        st.error("No valid resumes found.")
