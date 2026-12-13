import re
from typing import Any, Dict, List, Sequence


SECTION_PATTERNS = {
    "experience": r"(?:work|professional|employment)?\s*experience|work history|employment history",
    "education": r"\beducation(?:al background)?\b",
    "skills": r"\b(?:technical\s+)?skills\b|\bcompetencies\b",
    "summary": r"\b(?:professional\s+)?summary\b|\bcareer objective\b|\bobjective\b",
    "projects": r"\bprojects?\b",
    "certifications": r"\bcertifications?\b|\blicenses?\b",
}

CAREER_TERMS = {
    "analyst",
    "accountant",
    "administrator",
    "architect",
    "consultant",
    "designer",
    "developer",
    "engineer",
    "manager",
    "scientist",
    "specialist",
    "teacher",
    "technician",
}

ACTION_TERMS = {
    "built",
    "created",
    "designed",
    "developed",
    "implemented",
    "led",
    "managed",
    "maintained",
    "optimized",
    "provided",
    "supported",
}


def _contains_phrase(text: str, phrase: str) -> bool:
    phrase_pattern = re.escape(phrase.strip().lower())
    return bool(re.search(rf"(?<![a-z0-9]){phrase_pattern}(?![a-z0-9])", text))


def analyze_resume_relevance(text: str, job_profiles: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Check for resume-like structure and role/skill evidence before evaluation."""
    normalized_text = re.sub(r"\s+", " ", str(text or "").lower()).strip()
    lines = [
        re.sub(r"\s+", " ", line.lower()).strip()
        for line in str(text or "").splitlines()
        if line.strip()
    ]
    sections = [
        section
        for section, pattern in SECTION_PATTERNS.items()
        if any(
            re.fullmatch(rf"(?:{pattern})(?:\s*[:|\-]\s*.*)?", line)
            for line in lines
        )
    ]

    contact_found = bool(
        re.search(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", text or "", re.IGNORECASE)
        or re.search(r"(?:\+?\d[\d\s().-]{7,}\d)", text or "")
        or re.search(r"\blinked[\s-]?in\b", normalized_text)
    )

    profile_skills: List[str] = []
    profile_role_terms = set(CAREER_TERMS)
    for profile in job_profiles:
        required_skills = re.split(r"[,;|]+", str(profile.get("required_skills", "")))
        profile_skills.extend(skill.strip() for skill in required_skills if skill.strip())
        role_title = str(profile.get("job_title", "")).lower()
        profile_role_terms.update(
            word.lower()
            for word in re.findall(r"[a-zA-Z][a-zA-Z-]+", role_title)
            if len(word) > 3
        )

    detected_skills = sorted(
        {
            skill.strip()
            for skill in profile_skills
            if _contains_phrase(normalized_text, skill)
        },
        key=str.lower,
    )
    has_role_title = any(
        _contains_phrase(normalized_text, term) for term in profile_role_terms
    )
    has_career_language = has_role_title or any(
        _contains_phrase(normalized_text, term) for term in ACTION_TERMS
    )
    has_work_or_project_section = any(
        section in sections for section in ("experience", "projects")
    )
    has_resume_structure = (
        len(sections) >= 2
        and (bool(detected_skills) or has_role_title or contact_found)
    ) or (
        has_work_or_project_section
        and (bool(detected_skills) or has_role_title or contact_found)
    ) or (
        contact_found
        and len(detected_skills) >= 2
        and has_role_title
    ) or (
        len(detected_skills) >= 3 and has_role_title and bool(sections)
    )

    return {
        "is_resume": has_resume_structure,
        "detected_sections": sections,
        "detected_relevant_skills": detected_skills,
        "has_contact_details": contact_found,
        "has_career_language": has_career_language,
    }
