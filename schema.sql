CREATE TABLE IF NOT EXISTS job_listings (
    id INTEGER PRIMARY KEY,
    job_title TEXT,
    category TEXT,
    required_skills TEXT,
    description TEXT
);

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL COLLATE NOCASE UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS resume_evaluations (
    id INTEGER PRIMARY KEY,
    user_id INTEGER REFERENCES users(id),
    filename TEXT,
    extracted_skills TEXT,
    ats_score INTEGER,
    predicted_role TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
