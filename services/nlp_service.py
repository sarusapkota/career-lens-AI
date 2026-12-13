import re
from typing import Dict, Iterable, List, Set

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

try:
    nltk.data.find("corpora/words")
except LookupError:
    nltk.download("words", quiet=True)

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet", quiet=True)


class NLPService:
    """Service for basic text cleaning and skills extraction."""

    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))

    def clean_text(self, text: str) -> str:
        """Lowercase, strip punctuation, remove stopwords, and lemmatize text."""
        if text is None:
            raise ValueError("Text input cannot be None.")

        cleaned = str(text)
        cleaned = cleaned.lower()
        cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        tokens = [token for token in cleaned.split() if token not in self.stop_words]
        normalized_tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        return " ".join(normalized_tokens)

    def extract_skills(self, text: str) -> List[str]:
        """Extract skills using a predefined taxonomy dictionary."""
        if text is None or not str(text).strip():
            raise ValueError("Text input cannot be empty.")

        cleaned_text = self.clean_text(text)
        skill_taxonomy: Dict[str, List[str]] = {
            "python": ["python", "py"],
            "flask": ["flask", "flask framework"],
            "django": ["django"],
            "sql": ["sql", "sqlite", "postgresql", "mysql"],
            "javascript": ["javascript", "js"],
            "react": ["react", "reactjs"],
            "html": ["html", "html5"],
            "css": ["css", "css3"],
            "rest api": ["rest api", "restful", "api"],
            "docker": ["docker", "containerization"],
            "kubernetes": ["kubernetes", "k8s"],
            "aws": ["aws", "amazon web service"],
            "azure": ["azure", "microsoft azure"],
            "machine learning": ["machine learning", "ml", "ml model"],
            "data engineering": ["data engineering", "etl", "spark", "airflow"],
            "pandas": ["pandas"],
            "numpy": ["numpy"],
            "scikit-learn": ["scikit learn", "sklearn", "scikit-learn"],
            "tensorflow": ["tensorflow"],
            "pytorch": ["pytorch"],
            "git": ["git", "github", "gitlab"],
            "java": ["java"],
            "c++": ["c++", "cpp"],
            "typescript": ["typescript", "ts"],
            "nodejs": ["nodejs", "node js"],
            "tableau": ["tableau"],
            "power bi": ["power bi"],
            "communication": ["communication", "stakeholder communication"],
            "leadership": ["leadership", "team leadership"],
            "problem solving": ["problem solving", "troubleshooting"],
            "project management": ["project management", "agile", "scrum"],
            "ui ux": ["ui ux", "user interface", "ux"],
        }

        extracted: Set[str] = set()
        for skill_name, aliases in skill_taxonomy.items():
            for alias in aliases:
                if alias in cleaned_text:
                    extracted.add(skill_name)
                    break

        return sorted(extracted)


def create_nlp_service() -> NLPService:
    return NLPService()
