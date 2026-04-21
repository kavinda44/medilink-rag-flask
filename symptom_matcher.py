import numpy as np
import re

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.tokenize import sent_tokenize
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class SymptomMatcher:
    def __init__(self, symptoms_list):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.symptoms = symptoms_list
        self.symptom_vectors = self.model.encode(
            self.symptoms,
            normalize_embeddings=True
        )
        self.stop_words = set(stopwords.words('english'))
        print("Initialized SymptomMatcher")

    def _preprocess(self, text):
        text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
        tokens = word_tokenize(text)
        filtered = [w for w in tokens if w not in self.stop_words]
        return " ".join(filtered)

    def match(self, user_text, max_symptoms=17):
        detected = set()

        for sent in sent_tokenize(user_text):
            clean_sent = self._preprocess(sent)
            if not clean_sent.strip():
                continue

            sent_vector = self.model.encode([sent], normalize_embeddings=True)
            scores = cosine_similarity(sent_vector, self.symptom_vectors)[0]

            idx = np.argmax(scores)
            detected.add(self.symptoms[idx])

        return list(detected)[:max_symptoms]