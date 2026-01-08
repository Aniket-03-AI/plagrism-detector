🔍 AI Plagiarism Detector (NLP Project)

An AI-based plagiarism detection system that identifies and highlights plagiarized content using Natural Language Processing techniques.

🚀 Features

Sentence-level plagiarism detection
Text input and PDF upload support
Plagiarism highlighting (copied vs original sentences)
Web-based UI built using Streamlit

🧠 Technologies Used

Python
Natural Language Processing (NLTK)
TF-IDF Vectorization
Cosine Similarit
Streamlit
PyPDF2

⚙️ How It Works

Text is preprocessed (tokenization, stopword removal, cleaning)
Sentences are vectorized using TF-IDF
Cosine similarity is calculated between sentence pairs
Highly similar sentences are flagged and highlighted

▶️ How to Run
pip install nltk scikit-learn streamlit PyPDF2
streamlit run app.py

📌 Future Improvements

Semantic plagiarism detection using BERT
OCR support for scanned PDFs
Internet-based plagiarism checking
