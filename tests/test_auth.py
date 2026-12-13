import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import app as career_app
import seed_data


class AuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.original_app_database_path = career_app.DATABASE_PATH
        self.original_seed_database_path = seed_data.DB_PATH
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "test.db"
        career_app.DATABASE_PATH = self.database_path
        seed_data.DB_PATH = self.database_path
        seed_data.initialize_database()
        career_app.app.config.update(TESTING=True, SECRET_KEY="test-secret")
        self.client = career_app.app.test_client()

    def tearDown(self):
        career_app.DATABASE_PATH = self.original_app_database_path
        seed_data.DB_PATH = self.original_seed_database_path
        self.temp_dir.cleanup()

    def csrf_token(self, client=None):
        with (client or self.client).session_transaction() as auth_session:
            return auth_session["csrf_token"]

    def register(self, client, email):
        client.get("/register")
        return client.post(
            "/register",
            data={
                "email": email,
                "password": "secure-pass-123",
                "_csrf_token": self.csrf_token(client),
            },
            follow_redirects=True,
        )

    def test_dashboard_and_apis_require_authentication(self):
        self.assertEqual(self.client.get("/").status_code, 302)
        self.assertEqual(self.client.get("/api/history").status_code, 401)
        self.assertEqual(self.client.get("/api/jobs").status_code, 401)

    def test_registration_login_and_logout(self):
        response = self.register(self.client, "person@example.com")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"person@example.com", response.data)

        logout_response = self.client.post(
            "/logout",
            data={"_csrf_token": self.csrf_token()},
        )
        self.assertEqual(logout_response.status_code, 302)
        self.assertEqual(self.client.get("/").status_code, 302)

        self.client.get("/login")
        login_response = self.client.post(
            "/login",
            data={
                "email": "person@example.com",
                "password": "secure-pass-123",
                "_csrf_token": self.csrf_token(),
            },
            follow_redirects=True,
        )
        self.assertEqual(login_response.status_code, 200)
        self.assertIn(b"person@example.com", login_response.data)

    def test_evaluation_history_is_private_per_user(self):
        self.register(self.client, "first@example.com")
        with self.client.session_transaction() as auth_session:
            first_user_id = auth_session["user_id"]
        career_app.save_evaluation(first_user_id, "resume.pdf", ["Python"], 80, "Engineer")

        other_client = career_app.app.test_client()
        self.register(other_client, "second@example.com")
        self.assertEqual(other_client.get("/api/history").json["history"], [])
        self.assertEqual(len(self.client.get("/api/history").json["history"]), 1)

    def test_registration_rejects_short_password_and_duplicate_email(self):
        self.client.get("/register")
        short_password_response = self.client.post(
            "/register",
            data={
                "email": "person@example.com",
                "password": "short",
                "_csrf_token": self.csrf_token(),
            },
        )
        self.assertEqual(short_password_response.status_code, 400)

        self.register(self.client, "person@example.com")
        duplicate_client = career_app.app.test_client()
        duplicate_client.get("/register")
        duplicate_response = duplicate_client.post(
            "/register",
            data={
                "email": "person@example.com",
                "password": "secure-pass-123",
                "_csrf_token": self.csrf_token(duplicate_client),
            },
        )
        self.assertEqual(duplicate_response.status_code, 400)

    def test_registration_requires_a_valid_csrf_token(self):
        response = self.client.post(
            "/register",
            data={"email": "person@example.com", "password": "secure-pass-123"},
        )
        self.assertEqual(response.status_code, 400)
        with career_app.get_db_connection() as connection:
            user_count = connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        self.assertEqual(user_count, 0)

    def test_database_initialization_migrates_existing_evaluations(self):
        legacy_database = Path(self.temp_dir.name) / "legacy.db"
        with closing(sqlite3.connect(legacy_database)) as connection, connection:
            connection.executescript(
                """
                CREATE TABLE job_listings (
                    id INTEGER PRIMARY KEY,
                    job_title TEXT,
                    category TEXT,
                    required_skills TEXT,
                    description TEXT
                );
                CREATE TABLE resume_evaluations (
                    id INTEGER PRIMARY KEY,
                    filename TEXT,
                    extracted_skills TEXT,
                    ats_score INTEGER,
                    predicted_role TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                INSERT INTO resume_evaluations
                    (filename, extracted_skills, ats_score, predicted_role)
                VALUES ('existing.pdf', 'Python', 75, 'Engineer');
                """
            )
        seed_data.DB_PATH = legacy_database
        seed_data.initialize_database()

        with closing(sqlite3.connect(legacy_database)) as connection:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(resume_evaluations)")}
            existing_record = connection.execute(
                "SELECT filename, ats_score FROM resume_evaluations"
            ).fetchone()
        self.assertIn("user_id", columns)
        self.assertEqual(existing_record, ("existing.pdf", 75))


if __name__ == "__main__":
    unittest.main()
