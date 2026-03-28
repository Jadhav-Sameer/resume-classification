# 📄 Resume Classification

## 🚀 Overview
This project automates resume screening using NLP and Machine Learning. 
It classifies resumes into job categories and extracts key insights like skills and experience.

## 🎯 Features
- Upload PDF, DOCX, or ZIP resumes
- Classification using ML model
- Skill extraction
- Experience detection
- Confidence-based ranking
- Download results as CSV

## 🧠 Tech Stack
- Python
- scikit-learn (Linear SVM)
- Streamlit
- NLP (TF-IDF, regex, feature engineering)

## ⚙️ How It Works
1. Extract text from resumes
2. Generate features
3. Predict category using trained model
4. Display results in dashboard

## ▶️ Run Locally
```bash
git clone <your-repo-link>
cd resume-classification
pip install -r requirements.txt
streamlit run app/streamlit_app.py