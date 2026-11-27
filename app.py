import streamlit as st
import joblib

@st.cache_resource
def load():
    return joblib.load("model.joblib"), joblib.load("vectorizer.joblib")

model, vectorizer = load()

st.title("Human or AI?")
st.write("Paste a paragraph or essay. 100+ words works best.")
text = st.text_area("Your text", height=250)

if st.button("Check"):
    if len(text.split()) < 40:
        st.warning("Please paste at least 40 words.")
    else:
        ai = model.predict_proba(vectorizer.transform([text]))[0][1]
        if ai >= 0.70:
            st.error(f"🤖 AI-written ({ai * 100:.0f}% AI)")
        elif ai <= 0.40:
            st.success(f"🧑 Human-written ({ai * 100:.0f}% AI)")
        else:
            st.info(f"🤔 Not sure ({ai * 100:.0f}% AI)")

st.caption("Made by Areeba Majid, BSCS, Women University Multan. "
           "This tool can be wrong: never use it alone to accuse anyone.")
