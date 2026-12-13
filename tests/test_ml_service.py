import tempfile
import unittest
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from services.ml_service import MLService, MLServiceError


class MLServiceTests(unittest.TestCase):
    def test_colab_pipeline_predicts_from_full_resume_text(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir)
            pipeline = Pipeline(
                [
                    ("tfidf", TfidfVectorizer()),
                    ("classifier", LogisticRegression(random_state=42)),
                ]
            )
            pipeline.fit(
                [
                    "python flask backend api database",
                    "python django server backend development",
                    "react javascript frontend css interface",
                    "javascript html css frontend design",
                ],
                ["Backend Developer", "Backend Developer", "Frontend Developer", "Frontend Developer"],
            )
            models_dir = model_dir / "models"
            models_dir.mkdir()
            joblib.dump(pipeline, models_dir / "career_role_model.pkl")
            service = MLService(model_dir=str(model_dir))

            prediction = service.predict_role(
                {"python"},
                resume_text="Experienced backend developer building Python APIs with Flask.",
            )

            self.assertEqual(prediction, "Backend Developer")
            self.assertIsNotNone(service.model)

    def test_evaluate_resume_returns_model_prediction_and_job_matches(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir)
            models_dir = model_dir / "models"
            models_dir.mkdir()
            pipeline = Pipeline(
                [
                    ("tfidf", TfidfVectorizer()),
                    ("classifier", LogisticRegression(random_state=42)),
                ]
            )
            pipeline.fit(
                [
                    "python flask backend api database",
                    "python django server backend development",
                    "react javascript frontend css interface",
                    "javascript html css frontend design",
                ],
                ["Backend Developer", "Backend Developer", "Frontend Developer", "Frontend Developer"],
            )
            joblib.dump(pipeline, models_dir / "career_role_model.pkl")
            service = MLService(model_dir=str(model_dir))
            jobs = [
                {
                    "job_title": "Backend Developer",
                    "category": "Engineering",
                    "required_skills": "Python, Flask, SQL",
                    "description": "Build Python APIs and backend services.",
                },
                {
                    "job_title": "Frontend Developer",
                    "category": "Engineering",
                    "required_skills": "JavaScript, React, CSS",
                    "description": "Build frontend applications.",
                },
            ]

            result = service.evaluate_resume(
                "Experienced backend developer building Python APIs with Flask.",
                jobs,
            )

            self.assertEqual(result["predicted_role"], "Backend Developer")
            self.assertEqual(result["best_match"]["job_title"], "Backend Developer")
            self.assertEqual(len(result["match_scores"]), 2)

    def test_skills_fallback_remains_available_without_exported_pipeline(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            service = MLService(model_dir=temp_dir)
            profiles = [
                {
                    "job_title": "Backend Developer",
                    "required_skills": "Python, Flask, REST API, SQL",
                },
                {
                    "job_title": "Frontend Developer",
                    "required_skills": "JavaScript, React, HTML, CSS",
                },
            ]

            prediction = service.predict_role({"python", "flask"}, job_profiles=profiles)

            self.assertEqual(prediction, "Backend Developer")

    def test_invalid_exported_model_logs_error_and_uses_fallback(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir)
            models_dir = model_dir / "models"
            models_dir.mkdir()
            joblib.dump(object(), models_dir / "career_role_model.pkl")
            profiles = [
                {
                    "job_title": "Backend Developer",
                    "required_skills": "Python, Flask, REST API, SQL",
                },
                {
                    "job_title": "Frontend Developer",
                    "required_skills": "JavaScript, React, HTML, CSS",
                },
            ]

            with self.assertLogs("services.ml_service", level="ERROR"):
                service = MLService(model_dir=str(model_dir))
                service.predict_role(
                    {"python"},
                    job_profiles=profiles,
                    resume_text="Backend developer with Python experience.",
                )
            self.assertEqual(service.predict_role({"python", "flask"}, profiles), "Backend Developer")

    def test_evaluate_resume_rejects_empty_text(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            service = MLService(model_dir=temp_dir)

            with self.assertRaisesRegex(MLServiceError, "Resume text is empty or invalid"):
                service.evaluate_resume(
                    " \n\t ",
                    [{"job_title": "Backend Developer", "required_skills": "Python"}],
                )


if __name__ == "__main__":
    unittest.main()
