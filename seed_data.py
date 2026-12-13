import csv
import sqlite3
from contextlib import closing
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "instance" / "database.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"
DATASET_CANDIDATES = (
    BASE_DIR / "data" / "resume_dataset.csv",
    BASE_DIR.parent / "resume_dataset.csv",
    BASE_DIR / "resume_dataset.csv",
)

JOB_LISTINGS = [
    (
        "Backend Developer",
        "Engineering",
        "Python, Flask, REST API, SQL, Git, Docker",
        "Design and maintain server-side applications, build secure APIs, and collaborate with frontend teams to deliver scalable backend solutions.",
    ),
    (
        "Data Engineer",
        "Data",
        "ETL, SQL, Python, Spark, Airflow, Data Warehousing",
        "Build and optimize data pipelines, ensure data quality, and support analytics and machine learning workflows with reliable infrastructure.",
    ),
    (
        "Frontend Developer",
        "Engineering",
        "JavaScript, React, HTML, CSS, UI/UX, Responsive Design",
        "Develop user-facing interfaces, implement responsive layouts, and work closely with product teams to create high-quality web experiences.",
    ),
    (
        "Machine Learning Engineer",
        "AI",
        "Python, Machine Learning, TensorFlow, PyTorch, Data Modeling, MLOps",
        "Research, train, and deploy machine learning models while integrating them into production systems with monitoring and testing processes.",
    ),
]


def _infer_category(job_title):
    title = (job_title or "").lower()
    if any(token in title for token in ("data analyst", "data scientist", "analytics", "bi")):
        return "Data"
    if any(token in title for token in ("devops", "cloud", "infrastructure", "platform")):
        return "Infrastructure"
    if any(token in title for token in ("developer", "engineer", "frontend", "backend", "web")):
        return "Engineering"
    return "General"


def _load_default_job_listings():
    for dataset_path in DATASET_CANDIDATES:
        if not dataset_path.exists():
            continue
        try:
            with dataset_path.open("r", encoding="utf-8", newline="") as csv_file:
                reader = csv.DictReader(csv_file)
                job_rows = []
                for row in reader:
                    title = (row.get("career_role") or "").strip()
                    skills = (row.get("resume_text") or "").strip()
                    if not title or not skills:
                        continue
                    job_rows.append(
                        (
                            title,
                            _infer_category(title),
                            skills,
                            f"Career profile for {title}. Use this role as a benchmark for matching resumes to the right job track.",
                        )
                    )
                if job_rows:
                    return job_rows
        except (OSError, csv.Error):
            continue
    return JOB_LISTINGS


def initialize_database():
    db_path = Path(DB_PATH)
    schema_path = Path(SCHEMA_PATH)
    db_path.parent.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(db_path)) as connection, connection:
        connection.execute("PRAGMA foreign_keys = ON")
        schema_sql = schema_path.read_text(encoding="utf-8")
        connection.executescript(schema_sql)

        evaluation_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(resume_evaluations)")
        }
        if "user_id" not in evaluation_columns:
            connection.execute(
                "ALTER TABLE resume_evaluations ADD COLUMN user_id INTEGER REFERENCES users(id)"
            )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_resume_evaluations_user_id "
            "ON resume_evaluations(user_id)"
        )

        existing_count = connection.execute(
            "SELECT COUNT(*) FROM job_listings"
        ).fetchone()[0]

        if existing_count == 0:
            job_listings = _load_default_job_listings()
            connection.executemany(
                """
                INSERT INTO job_listings (job_title, category, required_skills, description)
                VALUES (?, ?, ?, ?)
                """,
                job_listings,
            )


if __name__ == "__main__":
    initialize_database()
    print(f"Database initialized at: {DB_PATH}")
