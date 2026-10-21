import os
import PyPDF2


def extract_text_from_pdf(file_path):
    """
    Extract text from a PDF resume.
    """

    text = ""

    try:
        with open(file_path, "rb") as file:

            reader = PyPDF2.PdfReader(file)

            for page in reader.pages:

                page_text = page.extract_text()

                if page_text:
                    text += page_text + "\n"

    except Exception as e:

        print("Resume reading error:", e)

    return text.strip()


def analyze_resume(file_path):
    """
    Analyze the uploaded resume
    and return extracted resume information.
    """

    if not os.path.exists(file_path):

        return {
            "success": False,
            "text": "",
            "skills": [],
            "message": "Resume file not found."
        }


    resume_text = extract_text_from_pdf(
        file_path
    )


    if not resume_text:

        return {
            "success": False,
            "text": "",
            "skills": [],
            "message": "Could not extract text from resume."
        }


    # Common skills to detect
    possible_skills = [
        "Python",
        "Java",
        "C",
        "C++",
        "SQL",
        "HTML",
        "CSS",
        "JavaScript",
        "Flask",
        "Django",
        "Machine Learning",
        "Deep Learning",
        "Artificial Intelligence",
        "Data Science",
        "Data Analysis",
        "Pandas",
        "NumPy",
        "TensorFlow",
        "PyTorch",
        "Power BI",
        "Excel",
        "Git",
        "GitHub"
    ]


    detected_skills = []

    resume_lower = resume_text.lower()


    for skill in possible_skills:

        if skill.lower() in resume_lower:

            detected_skills.append(skill)


    return {
        "success": True,
        "text": resume_text,
        "skills": detected_skills,
        "message": "Resume analyzed successfully."
    }