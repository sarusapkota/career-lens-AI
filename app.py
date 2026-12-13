import os
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
from pathlib import Path

from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from config import DATABASE_PATH, MAX_CONTENT_LENGTH, UPLOAD_FOLDER
from seed_data import initialize_database
from services.ml_service import MLService
from services.nlp_service import NLPService
from services.pdf_service import extract_text_from_image, extract_text_from_pdf
from services.resume_validation_service import analyze_resume_relevance

app = Flask(__name__, template_folder="templates")
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["JSON_SORT_KEYS"] = False
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("SESSION_COOKIE_SECURE", "").lower() == "true"


@contextmanager
def get_db_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            yield connection
    finally:
        connection.close()


def fetch_job_profiles():
    query = """
        SELECT id, job_title, category, required_skills, description
        FROM job_listings
        ORDER BY id ASC
    """
    with get_db_connection() as connection:
        rows = connection.execute(query).fetchall()
    return [dict(row) for row in rows]


def save_evaluation(user_id, filename, extracted_skills, ats_score, predicted_role):
    insert_sql = """
        INSERT INTO resume_evaluations (user_id, filename, extracted_skills, ats_score, predicted_role)
        VALUES (?, ?, ?, ?, ?)
    """
    with get_db_connection() as connection:
        connection.execute(
            insert_sql,
            (
                user_id,
                filename,
                ", ".join(extracted_skills),
                int(ats_score),
                predicted_role,
            ),
        )
        connection.commit()


def fetch_history(user_id):
    query = """
        SELECT id, filename, extracted_skills, ats_score, predicted_role, created_at
        FROM resume_evaluations
        WHERE user_id = ?
        ORDER BY created_at DESC
    """
    with get_db_connection() as connection:
        rows = connection.execute(query, (user_id,)).fetchall()
    return [dict(row) for row in rows]


def csrf_token():
    token = session.get("csrf_token")
    if token is None:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token


def valid_csrf_token():
    token = request.form.get("_csrf_token") or request.headers.get("X-CSRF-Token")
    expected_token = session.get("csrf_token")
    return bool(token and expected_token and secrets.compare_digest(token, expected_token))


def login_required(view_function):
    @wraps(view_function)
    def wrapped_view(*args, **kwargs):
        if session.get("user_id") is None:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required", "message": "Please log in to continue."}), 401
            return redirect(url_for("login"))
        return view_function(*args, **kwargs)

    return wrapped_view


def sign_in(user):
    session.clear()
    session.permanent = True
    session["user_id"] = user["id"]
    session["user_email"] = user["email"]
    session["csrf_token"] = secrets.token_urlsafe(32)


def normalize_skill_name(skill):
    normalized = re.sub(r"[^a-z0-9+#]+", " ", str(skill).lower())
    return re.sub(r"\s+", " ", normalized).strip()


@app.errorhandler(400)
def bad_request(error):
    return jsonify({"error": "Bad Request", "message": str(error)}), 400


@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Not Found", "message": str(error)}), 404


@app.errorhandler(413)
def request_too_large(error):
    return jsonify({"error": "File too large", "message": "Maximum upload size is 16MB."}), 413


@app.errorhandler(500)
def internal_server_error(error):
    return jsonify({"error": "Internal Server Error", "message": "An unexpected server error occurred."}), 500


@app.route("/")
@login_required
def index():
    return render_template(
        "index.html",
        user_email=session["user_email"],
        csrf_token=csrf_token(),
    )


@app.route("/register", methods=["GET", "POST"])
def register():
    if session.get("user_id") is not None:
        return redirect(url_for("index"))

    error = None
    if request.method == "POST":
        if not valid_csrf_token():
            error = "Your form session expired. Please try again."
        else:
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
                error = "Enter a valid email address."
            elif len(password) < 8:
                error = "Your password must be at least 8 characters."
            else:
                try:
                    with get_db_connection() as connection:
                        cursor = connection.execute(
                            "INSERT INTO users (email, password_hash) VALUES (?, ?)",
                            (email, generate_password_hash(password)),
                        )
                        user = {"id": cursor.lastrowid, "email": email}
                except sqlite3.IntegrityError:
                    error = "An account with that email already exists."
                else:
                    sign_in(user)
                    return redirect(url_for("index"))

    return render_template("register.html", error=error, csrf_token=csrf_token()), 400 if error else 200


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id") is not None:
        return redirect(url_for("index"))

    error = None
    if request.method == "POST":
        if not valid_csrf_token():
            error = "Your form session expired. Please try again."
        else:
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            with get_db_connection() as connection:
                user = connection.execute(
                    "SELECT id, email, password_hash FROM users WHERE email = ?",
                    (email,),
                ).fetchone()
            if user is None or not check_password_hash(user["password_hash"], password):
                error = "Email or password is incorrect."
            else:
                sign_in(user)
                return redirect(url_for("index"))

    return render_template("login.html", error=error, csrf_token=csrf_token()), 400 if error else 200


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    if not valid_csrf_token():
        return jsonify({"error": "Invalid form token", "message": "Refresh the page and try again."}), 400
    session.clear()
    return redirect(url_for("login"))


@app.route("/api/jobs", methods=["GET"])
@login_required
def get_jobs():
    try:
        jobs = fetch_job_profiles()
        return jsonify({"jobs": jobs}), 200
    except Exception as exc:
        return jsonify({"error": "Failed to fetch job listings", "message": str(exc)}), 500


@app.route("/api/history", methods=["GET"])
@login_required
def get_history():
    try:
        history = fetch_history(session["user_id"])
        return jsonify({"history": history}), 200
    except Exception as exc:
        return jsonify({"error": "Failed to fetch evaluation history", "message": str(exc)}), 500


@app.route("/api/upload", methods=["POST"])
@login_required
def upload_resume():
    try:
        if not valid_csrf_token():
            return jsonify({"error": "Invalid form token", "message": "Refresh the page and try again."}), 400
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded", "message": "Please attach a resume PDF or image."}), 400

        uploaded_file = request.files["file"]
        if uploaded_file.filename == "":
            return jsonify({"error": "Empty filename", "message": "Please select a resume file to upload."}), 400

        filename = secure_filename(uploaded_file.filename)
        allowed_extensions = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        if Path(filename).suffix.lower() not in allowed_extensions:
            return jsonify({"error": "Invalid file type", "message": "Only PDF, PNG, JPG, JPEG, TIFF, or BMP files are allowed."}), 400

        save_dir = Path(app.config["UPLOAD_FOLDER"])
        save_dir.mkdir(exist_ok=True, parents=True)
        user_id = session["user_id"]
        user_save_dir = save_dir / str(user_id)
        user_save_dir.mkdir(exist_ok=True, parents=True)
        file_path = user_save_dir / f"{secrets.token_hex(8)}_{filename}"
        uploaded_file.save(str(file_path))

        file_extension = Path(filename).suffix.lower()
        if file_extension == ".pdf":
            resume_text = extract_text_from_pdf(str(file_path))
            error_type = "Unreadable PDF"
            error_message = "The uploaded PDF appears to be empty or unreadable."
        else:
            resume_text = extract_text_from_image(str(file_path))
            error_type = "Unreadable image"
            error_message = "The uploaded image appears to be empty or unreadable."

        if not resume_text or not resume_text.strip():
            return jsonify({"error": error_type, "message": error_message}), 400

        job_profiles = fetch_job_profiles()
        resume_assessment = analyze_resume_relevance(resume_text, job_profiles)
        if not resume_assessment["is_resume"]:
            return jsonify(
                {
                    "error": "Document is not a resume",
                    "message": "This document does not have enough resume-related structure or career information. Please upload a resume or CV.",
                }
            ), 400

        nlp_service = NLPService()
        extracted_skills = nlp_service.extract_skills(resume_text)

        ml_service = MLService(model_dir=str(Path(__file__).resolve().parent))
        evaluation = ml_service.evaluate_resume(resume_text, job_profiles)
        best_match = evaluation.get("best_match", {})
        required_skill_set = {
            normalize_skill_name(skill)
            for skill in re.split(r"[,;|]+", str(best_match.get("required_skills", "")))
            if skill.strip()
        }
        extracted_skill_set = {
            normalize_skill_name(skill)
            for skill in [*evaluation.get("extracted_skills", []), *extracted_skills]
            if str(skill).strip()
        }
        matched_skills = sorted(required_skill_set.intersection(extracted_skill_set))
        missing_skills = sorted(required_skill_set - extracted_skill_set)

        match_score = float(best_match.get("match_score", 0.0) if isinstance(best_match, dict) else 0.0)
        coverage = 0.0
        if required_skill_set:
            coverage = (len(matched_skills) / len(required_skill_set)) * 100.0
        ats_score = int(round((coverage * 0.7) + (match_score * 0.3)))
        ats_score = max(0, min(100, ats_score))

        predicted_role = evaluation.get("predicted_role", best_match.get("job_title", "Unknown"))
        save_evaluation(user_id, filename, extracted_skills, ats_score, predicted_role)

        target_job_matches = []
        for match in evaluation.get("match_scores", []):
            job_skills = {
                normalize_skill_name(skill)
                for skill in re.split(r"[,;|]+", str(match.get("required_skills", "")))
                if skill.strip()
            }
            target_job_matches.append(
                {
                    **match,
                    "matched_skills": sorted(job_skills.intersection(extracted_skill_set)),
                    "missing_skills": sorted(job_skills - extracted_skill_set),
                }
            )

        recommendations = []
        if missing_skills:
            recommendations.append(
                "If you have experience with these requirements, make it explicit with project or work examples: "
                + ", ".join(missing_skills[:6])
                + "."
            )
        if not any(section in resume_assessment["detected_sections"] for section in ("experience", "projects")):
            recommendations.append(
                "Add a clearly labeled experience or projects section with your responsibilities and measurable outcomes."
            )
        if not any(section in resume_assessment["detected_sections"] for section in ("education", "certifications")):
            recommendations.append(
                "Include relevant education, certifications, or training if applicable to your target role."
            )
        if not recommendations:
            recommendations.append(
                "Tailor the profile summary and strongest project examples to the top-matching role."
            )

        strengths = []
        if matched_skills:
            strengths.append(
                f"{len(matched_skills)} of {len(required_skill_set)} required skills for {best_match.get('job_title', 'the top role')} were found."
            )
        if resume_assessment["detected_sections"]:
            strengths.append(
                "Resume sections detected: " + ", ".join(resume_assessment["detected_sections"]) + "."
            )
        if not strengths:
            strengths.append("The document contains career-related information that can be evaluated.")

        report = {
            "summary": (
                f"Best text match: {best_match.get('job_title', 'Unknown')} "
                f"({match_score:.1f}% similarity), with {coverage:.1f}% coverage of its listed skills."
            ),
            "score_breakdown": {
                "overall_score": ats_score,
                "skill_coverage": round(coverage, 1),
                "job_similarity": round(match_score, 1),
                "formula": "Overall score = 70% required-skill coverage + 30% job-description similarity.",
            },
            "resume_word_count": len(resume_text.split()),
            "detected_sections": resume_assessment["detected_sections"],
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "additional_skills": sorted(extracted_skill_set - required_skill_set),
            "strengths": strengths,
            "recommendations": recommendations,
            "best_match_description": best_match.get("description", ""),
        }

        response_payload = {
            "filename": filename,
            "extracted_skills": sorted(extracted_skill_set),
            "matched_skills": matched_skills,
            "ats_score": ats_score,
            "missing_skills": missing_skills,
            "target_job_matches": target_job_matches,
            "predicted_career_role": predicted_role,
            "best_match": best_match,
            "report": report,
        }
        return jsonify(response_payload), 200

    except FileNotFoundError as exc:
        return jsonify({"error": "File not found", "message": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": "Document processing failed", "message": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": "Upload processing failed", "message": str(exc)}), 500


if __name__ == "__main__":
    initialize_database()
    app.run(debug=True, host="0.0.0.0", port=5000)
