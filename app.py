from flask import Flask, render_template, request
import os
import PyPDF2
from gemini_ai import evaluate_answer

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ---------------- Resume Reader ----------------

def read_resume(path):

    text = ""

    with open(path, "rb") as file:

        reader = PyPDF2.PdfReader(file)

        for page in reader.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text

    return text


# ---------------- Question Generator ----------------

def generate_questions(resume_text):

    resume_text = resume_text.lower()

    questions = []

    if "python" in resume_text:
        questions.append("Explain Python and its advantages.")

    if "java" in resume_text:
        questions.append("Explain Object Oriented Programming in Java.")

    if "sql" in resume_text:
        questions.append("What is SQL?")

    if "ai" in resume_text:
        questions.append("What is Artificial Intelligence?")

    if "communication" in resume_text:
        questions.append("How do you communicate effectively in a team?")

    if "teamwork" in resume_text:
        questions.append("Describe your teamwork experience.")

    if "problem solving" in resume_text:
        questions.append("Describe a problem you solved.")

    if len(questions) == 0:

        questions = [
            "Tell me about yourself.",
            "What are your strengths?",
            "Why should we hire you?"
        ]

    return questions


# ---------------- Home ----------------

@app.route("/")
def home():
    return render_template("index.html")


# ---------------- Settings ----------------

@app.route("/settings", methods=["POST"])
def settings():

    file = request.files["resume"]

    if file and file.filename != "":

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)

        file.save(filepath)

        resume_text = read_resume(filepath)

        return render_template(
            "settings.html",
            resume=resume_text
        )

    return render_template("settings.html")


# ---------------- Interview ----------------

@app.route("/interview", methods=["POST"])
def interview():

    role = request.form.get("role")

    level = request.form.get("level")

    mode = request.form.get("mode")

    timer = request.form.get("timer")

    resume_text = request.form.get("resume")

    questions = generate_questions(resume_text)

    return render_template(
        "interview.html",
        questions=questions,
        role=role,
        level=level,
        mode=mode,
        timer=timer
    )
# ---------------- Result ----------------

@app.route("/result", methods=["POST"])
def result():

    score = 0.0
    feedback = []

    questions = request.form.getlist("question")

    for i, question in enumerate(questions, start=1):

        answer = request.form.get(f"answer{i}", "")

        if answer.strip() != "":

            ai_feedback = evaluate_answer(question, answer)

            feedback.append({
                "question": question,
                "answer": answer,
                "ai_feedback": ai_feedback
            })

            # Extract score from Gemini response
            try:
                for line in ai_feedback.split("\n"):

                    if "Score:" in line:

                        marks = float(
                            line.replace("Score:", "")
                                .split("/")[0]
                                .strip()
                        )

                        score += marks
                        break

            except:
                pass

    return render_template(
        "result.html",
        score=score,
        feedback=feedback
    )


# ---------------- Run Flask ----------------

if __name__ == "__main__":
    app.run(debug=True)