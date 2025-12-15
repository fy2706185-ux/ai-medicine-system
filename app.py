import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="AI Medicine Recommendation System",
    page_icon="💊",
    layout="centered"
)

# -----------------------------
# Title
# -----------------------------
st.markdown("<h1 style='text-align:center; color:#ff4081;'>🌟 AI Medicine Recommendation System</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align:center;'>Cloud-Based using Machine Learning</h4>", unsafe_allow_html=True)
st.write("---")

# -----------------------------
# Dataset
# -----------------------------
data = [
    {"disease":"Fever","keywords":"fever high temperature chills","medicine":"Paracetamol, Ibuprofen"},
    {"disease":"Headache","keywords":"headache migraine dizzy pain","medicine":"Paracetamol, Aspirin"},
    {"disease":"Stress","keywords":"stress anxiety tension worry","medicine":"Ashwagandha, Meditation"},
    {"disease":"Heart Attack","keywords":"chest pain shortness of breath nausea","medicine":"Aspirin, Nitroglycerin"},
    {"disease":"Cancer","keywords":"cancer tumor malignant growth","medicine":"Chemotherapy, Radiation"},
    {"disease":"Cold","keywords":"cough cold sneeze runny nose","medicine":"Paracetamol"},
    {"disease":"Diabetes","keywords":"high sugar frequent urination thirst","medicine":"Insulin, Metformin"},
    {"disease":"Asthma","keywords":"wheezing cough shortness of breath","medicine":"Inhalers"},
    {"disease":"Dengue","keywords":"fever rash joint pain","medicine":"Hydration, Paracetamol"},
    {"disease":"Malaria","keywords":"fever chills sweating","medicine":"Antimalarial Drugs"},
    {"disease":"Typhoid","keywords":"fever abdominal pain","medicine":"Antibiotics"},
    {"disease":"Stroke","keywords":"weakness speech difficulty","medicine":"Hospitalization"},

    # --------- MORE DISEASES ----------
    {"disease":"Hypertension","keywords":"high blood pressure headache dizziness","medicine":"Amlodipine, Beta-blockers"},
    {"disease":"Anxiety","keywords":"nervous worry panic stress","medicine":"SSRIs, Therapy"},
    {"disease":"Depression","keywords":"sadness low mood tired hopeless","medicine":"Therapy, Antidepressants"},
    {"disease":"Insomnia","keywords":"sleep problem sleepless tired","medicine":"Melatonin, Sleep Hygiene"},
    {"disease":"Obesity","keywords":"overweight weight gain fat","medicine":"Diet, Exercise"},
    {"disease":"Pneumonia","keywords":"cough fever chest pain","medicine":"Antibiotics"},
    {"disease":"Bronchitis","keywords":"cough mucus breathing problem","medicine":"Rest, Antibiotics"},
    {"disease":"Tuberculosis","keywords":"persistent cough weight loss night sweat","medicine":"Antitubercular Drugs"},
    {"disease":"Allergy","keywords":"itching rash sneezing swelling","medicine":"Antihistamines"},
    {"disease":"Skin Infection","keywords":"skin redness pus itching","medicine":"Antibiotics, Ointments"},
    {"disease":"Eczema","keywords":"itching dry skin rash","medicine":"Moisturizers, Steroids"},
    {"disease":"Gastritis","keywords":"stomach pain nausea acidity","medicine":"Antacids"},
    {"disease":"Ulcer","keywords":"stomach pain burning","medicine":"Antacids, Antibiotics"},
    {"disease":"Acid Reflux","keywords":"heartburn acid vomiting","medicine":"Antacids, Lifestyle Change"},
    {"disease":"Kidney Stones","keywords":"urine pain blood urine","medicine":"Painkillers, Hydration"},
    {"disease":"UTI","keywords":"urine burning frequent urination","medicine":"Antibiotics"},
    {"disease":"Anemia","keywords":"weakness fatigue pale","medicine":"Iron Supplements"},
    {"disease":"Vitamin D Deficiency","keywords":"bone pain weakness tired","medicine":"Vitamin D Supplements"},
    {"disease":"Vitamin B12 Deficiency","keywords":"fatigue tingling weakness","medicine":"B12 Supplements"},
    {"disease":"Hypothyroidism","keywords":"weight gain cold tired","medicine":"Thyroxine"},
    {"disease":"Hyperthyroidism","keywords":"weight loss heat palpitations","medicine":"Antithyroid Drugs"},
    {"disease":"Migraine","keywords":"severe headache nausea light sensitivity","medicine":"Sumatriptan"},
    {"disease":"Arthritis","keywords":"joint pain stiffness swelling","medicine":"Painkillers, Physiotherapy"},
    {"disease":"Back Pain","keywords":"back pain stiffness ache","medicine":"Painkillers, Exercise"},
    {"disease":"COVID-19","keywords":"fever cough loss of smell","medicine":"Supportive Care"},
    {"disease":"Chickenpox","keywords":"itchy rash fever","medicine":"Calamine Lotion"},
    {"disease":"Measles","keywords":"rash fever cough","medicine":"Supportive Care"},
    {"disease":"Mumps","keywords":"swollen glands fever pain","medicine":"Painkillers"},
    {"disease":"Hepatitis","keywords":"liver pain nausea jaundice","medicine":"Antivirals"},
    {"disease":"Gallstones","keywords":"abdominal pain nausea","medicine":"Painkillers, Surgery"},
    {"disease":"Appendicitis","keywords":"lower right abdominal pain nausea","medicine":"Surgery"}
]

df = pd.DataFrame(data)

# -----------------------------
# Machine Learning Training
# -----------------------------
X = df["keywords"]
y = df["disease"]

vectorizer = CountVectorizer()
X_vect = vectorizer.fit_transform(X)

model = MultinomialNB()
model.fit(X_vect, y)

# -----------------------------
# User Input
# -----------------------------
st.subheader("📝 Enter Your Symptoms")
symptoms = st.text_area("Example: fever, headache, cough", height=100)

# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Predict Disease"):
    if symptoms.strip() == "":
        st.warning("⚠️ Please enter symptoms first")
    else:
        symptoms_vect = vectorizer.transform([symptoms])
        disease_pred = model.predict(symptoms_vect)[0]
        medicine = df[df["disease"] == disease_pred]["medicine"].values[0]

        st.success(f"🦠 **Predicted Disease:** {disease_pred}")
        st.info(f"💊 **Recommended Medicine:** {medicine}")
        st.warning("⚠️ This is AI-based suggestion. Please consult a doctor.")

# -----------------------------
# Footer
# -----------------------------
st.write("---")
st.markdown("<p style='text-align:center;'>Developed by Fatima | Semester Project</p>", unsafe_allow_html=True)
