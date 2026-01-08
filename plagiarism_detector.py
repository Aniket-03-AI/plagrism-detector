import nltk
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK data (run once)
nltk.download('punkt')
nltk.download('stopwords')

# Text preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stopwords.words('english')]
    return " ".join(tokens)

# Input texts
text1 = input("Enter first text:\n")
text2 = input("\nEnter second text:\n")

# Preprocess texts
clean_text1 = preprocess_text(text1)
clean_text2 = preprocess_text(text2)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform([clean_text1, clean_text2])

# Cosine Similarity
similarity_score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
similarity_percentage = similarity_score * 100

# Output result
print("\n--- Plagiarism Result ---")
print(f"Similarity Percentage: {similarity_percentage:.2f}%")

if similarity_percentage > 70:
    print("Status: High Plagiarism Detected ❌")
elif similarity_percentage > 40:
    print("Status: Moderate Similarity ⚠️")
else:
    print("Status: Content is Original ✅")
