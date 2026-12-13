import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import MultinomialNB


class MLServiceError(Exception):
    """Custom exception for ML pipeline errors."""


logger = logging.getLogger(__name__)


class MLService:
    """Service for resume-to-job matching and role prediction."""

    def __init__(self, model_dir: Optional[str] = None):
        self.model_dir = Path(model_dir) if model_dir else Path(__file__).resolve().parent.parent
        self.model_dir.mkdir(exist_ok=True, parents=True)
        self.model_path = self.model_dir / "fallback_role_classifier.joblib"
        self.vectorizer_path = self.model_dir / "job_tfidf_vectorizer.joblib"
        self.trained_model_path = self.model_dir / "models" / "career_role_model.pkl"
        self.legacy_trained_model_path = self.model_dir / "role_classifier.joblib"
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.classifier: Optional[Any] = None
        self.model: Optional[Any] = self._load_trained_model()
        self.job_profiles: List[Dict[str, Any]] = []

    def _safe_lower(self, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip().lower()

    def normalize_skills(self, skills: Any) -> Set[str]:
        """Extract a clean set of skills from a CSV-like string or iterable."""
        if skills is None:
            return set()

        if isinstance(skills, (list, tuple, set)):
            raw_text = " ".join(str(item) for item in skills)
        else:
            raw_text = str(skills)

        tokens = re.split(r"[,;|/\n]+", raw_text)
        cleaned = set()
        for token in tokens:
            skill = re.sub(r"\s+", " ", token).strip()
            if skill:
                cleaned.add(skill.lower())
        return cleaned

    def extract_resume_skills(self, resume_text: str) -> Set[str]:
        """Extract candidate skill names from any resume text."""
        if not resume_text or not str(resume_text).strip():
            raise MLServiceError("Resume text is empty or invalid.")

        text = self._safe_lower(resume_text)
        known_skill_tokens = {
            "python",
            "flask",
            "django",
            "sql",
            "mysql",
            "postgresql",
            "mongodb",
            "javascript",
            "react",
            "html",
            "css",
            "rest",
            "api",
            "docker",
            "kubernetes",
            "aws",
            "azure",
            "gcp",
            "git",
            "etl",
            "spark",
            "pandas",
            "numpy",
            "scikit-learn",
            "machine learning",
            "tensorflow",
            "pytorch",
            "airflow",
            "data modeling",
            "mlops",
            "ui/ux",
            "responsive design",
            "tableau",
            "power bi",
            "java",
            "c++",
            "typescript",
            "node.js",
            "postgres",
        }

        extracted = set()
        words = re.findall(r"[a-zA-Z0-9.+/#-]+", text)
        for word in words:
            candidate = word.strip().lower()
            if candidate in known_skill_tokens:
                extracted.add(candidate)

        # Include multi-word skill phrases from the text when they are present.
        for skill in sorted(known_skill_tokens, key=len, reverse=True):
            if " " in skill and skill in text:
                extracted.add(skill)

        return extracted

    def calculate_skill_gap(self, required_skills: Any, extracted_skills: Any) -> List[str]:
        """Return the missing required skills relative to extracted resume skills."""
        required = self.normalize_skills(required_skills)
        extracted = self.normalize_skills(extracted_skills)
        missing = sorted(required - extracted)
        return missing

    def _prepare_job_documents(self, job_profiles: Sequence[Dict[str, Any]]) -> List[str]:
        if not job_profiles:
            raise MLServiceError("No job profiles provided for training or matching.")

        documents = []
        for job in job_profiles:
            title = self._safe_lower(job.get("job_title", ""))
            category = self._safe_lower(job.get("category", ""))
            required = self._safe_lower(job.get("required_skills", ""))
            description = self._safe_lower(job.get("description", ""))
            document = " ".join(part for part in [title, category, required, description] if part)
            documents.append(document)
        return documents

    def fit_similarity_model(self, job_profiles: Sequence[Dict[str, Any]]) -> Tuple[TfidfVectorizer, np.ndarray, List[str]]:
        """Train a TF-IDF vectorizer and compute cosine similarity against all job descriptions."""
        documents = self._prepare_job_documents(job_profiles)
        vectorizer = TfidfVectorizer(stop_words="english", lowercase=True, ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(documents)
        self.vectorizer = vectorizer
        self.job_profiles = list(job_profiles)
        return vectorizer, tfidf_matrix, documents

    def score_resume_against_jobs(self, resume_text: str, job_profiles: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Return job match scores plus the best matching role for a resume."""
        if not resume_text or not str(resume_text).strip():
            raise MLServiceError("Resume text is empty or invalid.")

        vectorizer, tfidf_matrix, documents = self.fit_similarity_model(job_profiles)
        resume_vector = vectorizer.transform([resume_text])
        similarity_scores = cosine_similarity(resume_vector, tfidf_matrix)[0]

        ranked_jobs = []
        for index, job in enumerate(job_profiles):
            score = float(similarity_scores[index])
            ranked_jobs.append(
                {
                    "job_title": job.get("job_title", "Unknown"),
                    "category": job.get("category", "Unknown"),
                    "required_skills": job.get("required_skills", ""),
                    "description": job.get("description", ""),
                    "match_score": round(score * 100, 2),
                }
            )

        ranked_jobs.sort(key=lambda item: item["match_score"], reverse=True)
        best_match = ranked_jobs[0] if ranked_jobs else {}

        return {
            "best_match": best_match,
            "ranked_jobs": ranked_jobs,
            "job_documents": documents,
        }

    def _build_role_training_data(self, job_profiles: Sequence[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
        labels: List[str] = []
        features: List[str] = []

        for job in job_profiles:
            title = str(job.get("job_title", "")).strip()
            required_skills = job.get("required_skills", "")
            if not title:
                continue
            labels.append(title)
            features.append(str(required_skills))

        if not labels:
            raise MLServiceError("Unable to build training data because no job titles were found.")

        return features, labels

    def train_fallback_classifier(self, job_profiles: Sequence[Dict[str, Any]]) -> Any:
        """Train a job-role classifier using required skills as features and serialize it."""
        try:
            feature_texts, labels = self._build_role_training_data(job_profiles)
            vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
            X = vectorizer.fit_transform(feature_texts)

            model = RandomForestClassifier(n_estimators=200, random_state=42)
            model.fit(X, labels)

            self.vectorizer = vectorizer
            self.classifier = model

            joblib.dump(model, self.model_path)
            joblib.dump(vectorizer, self.vectorizer_path)
            return model
        except Exception as exc:  # pragma: no cover - safety guard
            raise MLServiceError(f"Failed to train fallback classifier: {exc}") from exc

    def load_classifier(self) -> Any:
        """Load a serialized fallback classifier if present."""
        if not self.model_path.exists() or not self.vectorizer_path.exists():
            raise MLServiceError("Serialized classifier or vectorizer does not exist.")

        try:
            self.classifier = joblib.load(self.model_path)
            self.vectorizer = joblib.load(self.vectorizer_path)
            return self.classifier
        except Exception as exc:
            raise MLServiceError(f"Failed to load classifier from disk: {exc}") from exc

    def _load_trained_model(self) -> Optional[Any]:
        """Load the exported classifier at initialization, or use the legacy artifact."""
        model_paths = (self.trained_model_path, self.legacy_trained_model_path)
        for model_path in model_paths:
            if not model_path.is_file():
                continue
            try:
                model = joblib.load(model_path)
                if not callable(getattr(model, "predict", None)):
                    raise MLServiceError("Exported role classifier does not provide predict().")
                return model
            except Exception:
                logger.exception(
                    "Could not load role classifier from %s; trying the next available model.",
                    model_path,
                )
        logger.info(
            "No exported role classifier was loaded; using the skills-based fallback classifier."
        )
        return None

    def _predict_with_model(self, resume_text: str) -> str:
        if self.model is None:
            raise MLServiceError("The exported role classifier is not available.")
        try:
            prediction = self.model.predict([resume_text])
            if len(prediction) == 0:
                raise MLServiceError("The exported classifier returned no role prediction.")
            return str(prediction[0])
        except MLServiceError:
            raise
        except Exception as exc:
            raise MLServiceError(f"Role prediction failed: {exc}") from exc

    def predict_role(
        self,
        extracted_skills: Any,
        job_profiles: Optional[Sequence[Dict[str, Any]]] = None,
        resume_text: Optional[str] = None,
    ) -> str:
        """Predict from the exported full-text model, or use the local skills fallback."""
        if self.model is not None:
            if not resume_text or not resume_text.strip():
                raise MLServiceError("Resume text is required by the exported role classifier.")
            return self._predict_with_model(resume_text)

        if extracted_skills is None:
            raise MLServiceError("No extracted skills were supplied for prediction.")

        skill_text = " ".join(str(skill) for skill in self.normalize_skills(extracted_skills))
        if not skill_text:
            raise MLServiceError("No valid skill content was found for prediction.")

        try:
            if self.classifier is None or self.vectorizer is None:
                if job_profiles is None:
                    raise MLServiceError("Job profiles are required to train the fallback classifier.")
                self.train_fallback_classifier(job_profiles)

            if self.classifier is None or self.vectorizer is None:
                raise MLServiceError("Classifier or vectorizer is not available for prediction.")

            input_vector = self.vectorizer.transform([skill_text])
            prediction = self.classifier.predict(input_vector)
            if len(prediction) == 0:
                raise MLServiceError("The classifier returned no role prediction.")
            return str(prediction[0])
        except MLServiceError:
            raise
        except Exception as exc:
            raise MLServiceError(f"Role prediction failed: {exc}") from exc

    def evaluate_resume(self, resume_text: str, job_profiles: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Return match results, skill gap, and a predicted role for a resume."""
        try:
            if not isinstance(resume_text, str) or not resume_text.strip():
                raise MLServiceError("Resume text is empty or invalid.")

            extracted_skills = self.extract_resume_skills(resume_text)
            match_result = self.score_resume_against_jobs(resume_text, job_profiles)
            best_match = match_result["best_match"]
            required_skills = best_match.get("required_skills", "")

            skill_gap = self.calculate_skill_gap(required_skills, extracted_skills)
            if self.model is not None:
                predicted_role = self._predict_with_model(resume_text)
            else:
                predicted_role = self.predict_role(
                    extracted_skills,
                    job_profiles=job_profiles,
                )

            return {
                "extracted_skills": sorted(extracted_skills),
                "best_match": best_match,
                "match_scores": match_result["ranked_jobs"],
                "skill_gap": skill_gap,
                "predicted_role": predicted_role,
            }
        except MLServiceError:
            raise
        except Exception as exc:
            raise MLServiceError(f"Resume evaluation failed: {exc}") from exc


def create_default_ml_service(model_dir: Optional[str] = None) -> MLService:
    """Create and return a configured ML service instance."""
    return MLService(model_dir=model_dir)
