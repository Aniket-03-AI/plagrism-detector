import streamlit as st
st.write("🚨 THIS IS THE FILE STREAMLIT IS RUNNING 🚨")
import nltk
import string
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2

# Download NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

# -------- Helper Functions --------
def extract_text_from_pdf(pdf_file):
    text = ""
    reader = PyPDF2.PdfReader(pdf_file)
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def preprocess_sentence(sentence):
    sentence = sentence.lower()
    sentence = sentence.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(sentence)
    tokens = [w for w in tokens if w not in stopwords.words('english')]
    return " ".join(tokens)

def highlight_plagiarism(text1, text2, threshold=0.75):
    sentences1 = sent_tokenize(text1)
    sentences2 = sent_tokenize(text2)

    results = []

    for s1 in sentences1:
        clean_s1 = preprocess_sentence(s1)
        clean_sents2 = [preprocess_sentence(s2) for s2 in sentences2]

        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform([clean_s1] + clean_sents2)

        similarities = cosine_similarity(vectors[0:1], vectors[1:])[0]

        if max(similarities) >= threshold:
            results.append(("plag", s1))
        else:
            results.append(("orig", s1))

    return results

# -------- Streamlit UI --------
st.title("📄 AI Plagiarism Detector")
st.write("TF-IDF + Cosine Similarity (NLP Project)")

# ⭐ THIS IS THE PART YOU ARE MISSING
option = st.radio(
    "Choose Input Type",
    ("Text Input", "PDF Upload")
)

text1, text2 = "", ""

if option == "Text Input":
    text1 = st.text_area("Enter First Text")
    text2 = st.text_area("Enter Second Text")

elif option == "PDF Upload":
    pdf1 = st.file_uploader("Upload First PDF", type=["pdf"])
    pdf2 = st.file_uploader("Upload Second PDF", type=["pdf"])

    if pdf1 and pdf2:
        text1 = extract_text_from_pdf(pdf1)
        text2 = extract_text_from_pdf(pdf2)

if st.button("Check & Highlight Plagiarism"):
    if not text1 or not text2:
        st.warning("Please provide both inputs.")
    else:
        results = highlight_plagiarism(text1, text2)

        st.subheader("Highlighted Result")
        for tag, sentence in results:
            if tag == "plag":
                st.markdown(
                    f"<span style='color:red; font-weight:bold'>🔴 {sentence}</span>",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"<span style='color:green'>🟢 {sentence}</span>",
                    unsafe_allow_html=True
                )


