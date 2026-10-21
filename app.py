import os
import re
from datetime import date

import requests
from dotenv import load_dotenv

load_dotenv()

from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for
)

from pypdf import PdfReader

# =========================================================
# OPENROUTER - INTERVIEW + COMMUNICATION
# =========================================================

from openrouter_ai import (
    communication_chat,
    communication_result
)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free").strip()
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def ask_openrouter_for_interview(prompt, system_message=None):
    """Make an OpenRouter chat completion request. Does not use Gemini."""
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is missing from the .env file.")

    messages = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    messages.append({"role": "user", "content": prompt})

    response = requests.post(
        OPENROUTER_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://127.0.0.1:5000",
            "X-Title": "AI Interview Preparation Assistant"
        },
        json={"model": os.getenv("OPENROUTER_MODEL", "openrouter/free"),
              "messages": messages,
              "temperature": 0.3},
        timeout=90
    )
    if not response.ok:
        raise RuntimeError(f"OpenRouter API error {response.status_code}: {response.text[:500]}")
    data = response.json()
    choices = data.get("choices") or []
    content = choices[0].get("message", {}).get("content") if choices else None
    if isinstance(content, list):
        content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("OpenRouter returned an empty response.")
    return content.strip()


def generate_questions(resume_text, role, level):
    """Generate personalized interview questions using OpenRouter only."""
    if not resume_text or not resume_text.strip():
        raise RuntimeError("Resume text is empty. Please upload your resume first.")

    count = {"Easy": 5, "Medium": 8, "Hard": 10}.get(level, 5)
    resume_excerpt = resume_text[:10000]
    system = (
        "You are an experienced technical interviewer. "
        "Return interview questions only. Do not answer them."
    )
    prompt = f"""Generate exactly {count} distinct interview questions.
Candidate role: {role}
Difficulty: {level}
Use the resume details to personalize the questions. Focus on the candidate's real skills,
projects, education, and experience. Avoid repeating questions or inventing resume details.
Output each question on its own line, numbered 1. through {count}. Every line must be a
complete question. Do not include an introduction, headings, answers, or commentary.

RESUME:
{resume_excerpt}
"""
    last_error = None
    for attempt in range(2):
        try:
            request_prompt = prompt
            if attempt == 1:
                request_prompt = f"""Return {count} interview questions for role {role}, difficulty {level}.
Use these resume details: {resume_excerpt}
Return ONLY a numbered list. Put one question on each line. Do not add commentary."""
            text = ask_openrouter_for_interview(request_prompt, system)
            questions = []
            seen = set()
            for raw_line in text.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("```") or line.startswith("#"):
                    continue
                item = re.sub(
                    r"^\s*(?:(?:question\s*)?\d+\s*[.):\-]|[-*•]+)\s*",
                    "", line, flags=re.IGNORECASE
                ).strip().strip(" \t\"'")
                if not item:
                    continue
                looks_like_question = (
                    "?" in item
                    or re.match(
                        r"^(what|why|how|when|where|which|who|whom|whose|can|could|would|will|do|does|did|is|are|was|were|have|has|describe|explain|tell me|walk me through|compare|write|implement|discuss)\b",
                        item, flags=re.IGNORECASE
                    )
                )
                if looks_like_question:
                    item = item.rstrip(" .;")
                    if not item.endswith("?"):
                        item += "?"
                    key = re.sub(r"\W+", " ", item.lower()).strip()
                    if key and key not in seen:
                        questions.append(item)
                        seen.add(key)
            if questions:
                return questions[:count]
            last_error = "The model replied, but its response did not contain recognizable question lines."
        except Exception as exc:
            last_error = str(exc)

    raise RuntimeError(
        "OpenRouter could not generate usable interview questions after two attempts. "
        f"Details: {last_error}"
    )


def evaluate_interview_answer(question, answer):
    """Evaluate an answer using OpenRouter and return the result template."""
    answer = (answer or "").strip() or "No answer provided."
    prompt = f"""Evaluate this candidate's interview answer strictly and fairly.
Question: {question}
Candidate answer: {answer}
Rules: irrelevant or meaningless answers score 0/10. Answers under 10 words score at most 3/10. Assess correctness, relevance, communication, and confidence. Do not invent candidate claims.
Return exactly this format:
Score: X/10

Correctness:
[brief assessment]

Relevance:
[brief assessment]

Communication:
[brief assessment]

Confidence:
[brief assessment]

Correct Answer:
[accurate answer]

Improvement Tips:
- [tip 1]
- [tip 2]
"""
    result = ask_openrouter_for_interview(
        prompt,
        "You are a professional technical interviewer. Return only the requested evaluation format."
    )
    match = re.search(r"Score:\s*(\d+(?:\.\d+)?)\s*/\s*10", result, re.IGNORECASE)
    if not match:
        raise RuntimeError("OpenRouter response did not contain a valid Score: X/10.")
    score = max(0.0, min(10.0, float(match.group(1))))
    result = re.sub(r"Score:\s*\d+(?:\.\d+)?\s*/\s*10", f"Score: {score:g}/10", result, count=1, flags=re.IGNORECASE)
    return result


def make_closing_message(score):
    try:
        numeric_score = float(score)
    except (TypeError, ValueError):
        numeric_score = 0
    if numeric_score >= 40:
        return "Excellent work! Keep practising to maintain your interview readiness."
    if numeric_score >= 25:
        return "Good effort! Review the improvement tips and continue practising."
    return "You have completed the interview. Review each correct answer and practise again to improve."


# =========================================================
# OLLAMA - APTITUDE
# =========================================================
from ollama_ai import build_aptitude_test


# =========================================================
# FLASK APP
# =========================================================

app = Flask(__name__)

app.secret_key = "super_secret_key"


# =========================================================
# UPLOAD FOLDER
# =========================================================

UPLOAD_FOLDER = "uploads"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# =========================================================
# HELPER - READ RESUME FILE (PDF / TXT)
# =========================================================

def read_resume_file(file):
    """Return text extracted from an uploaded PDF or TXT file ('' if none)."""

    if not file or not file.filename:
        return ""

    filename = file.filename.lower()

    if filename.endswith(".pdf"):

        try:
            reader = PdfReader(file)
            extracted = ""

            for page in reader.pages:
                text = page.extract_text()
                if text:
                    extracted += text + "\n"

            return extracted.strip()

        except Exception as e:
            print("PDF Error:", e)
            return ""

    if filename.endswith(".txt"):

        try:
            return file.read().decode("utf-8", errors="ignore").strip()

        except Exception as e:
            print("TXT Error:", e)
            return ""

    return ""


# =========================================================
# HOME
# =========================================================

@app.route("/")
def home():

    return redirect(url_for("dashboard"))


# =========================================================
# DASHBOARD
# =========================================================

@app.route("/dashboard")
def dashboard():

    interview_records = session.get("interview_records", [])
    communication_records = session.get("communication_records", [])

    total_interviews = len(interview_records)
    questions_attempted = 0
    scores = []

    for record in interview_records:

        try:
            questions_attempted += int(record.get("total_questions", 0))
            scores.append(float(record.get("score", 0)))

        except (ValueError, TypeError):
            pass

    average_score = sum(scores) / len(scores) if scores else 0
    best_score = max(scores) if scores else 0

    recent_interviews = list(reversed(interview_records[-10:]))
    recent_interview = recent_interviews[0] if recent_interviews else None

    comm_scores = []

    for record in communication_records:

        try:
            comm_scores.append(float(record.get("score", 0)))

        except (ValueError, TypeError):
            pass

    communication_score = sum(comm_scores) / len(comm_scores) if comm_scores else 0

    return render_template(
        "dashboard.html",
        total_interviews=total_interviews,
        questions_attempted=questions_attempted,
        average_score=round(average_score, 1),
        best_score=round(best_score, 1),
        total_communication=len(communication_records),
        communication_score=round(communication_score, 1),
        recent_interviews=recent_interviews,
        recent_interview=recent_interview,
        resume=session.get("resume", ""),
        role=session.get("role", "Not selected"),
        level=session.get("level", "Not selected")
    )


# =========================================================
# INTERVIEW HISTORY
# =========================================================

@app.route("/history")
def history():

    interview_records = session.get("interview_records", [])

    return render_template(
        "history.html",
        interview_records=list(reversed(interview_records))
    )


# =========================================================
# RESUME UPLOAD
# =========================================================

@app.route("/upload", methods=["GET", "POST"])
def upload_resume():

    if request.method == "POST":

        resume_text = request.form.get("resume_text", "").strip()

        if "resume_file" in request.files:

            extracted = read_resume_file(request.files["resume_file"])

            if extracted:
                resume_text = extracted

        if resume_text:
            session["resume"] = resume_text

        return redirect(url_for("settings"))

    return render_template("upload.html", resume=session.get("resume", ""))


# =========================================================
# RESUME ANALYSIS
# =========================================================

@app.route("/resume_analysis")
def resume_analysis():

    resume_text = session.get("resume", "")

    if not resume_text:
        return redirect(url_for("upload_resume"))

    try:
        from resume_analyzer import analyze_resume

        analysis = analyze_resume(resume_text)

    except Exception as e:
        print("Resume analysis error:", e)
        analysis = "Resume analysis is currently unavailable."

    return render_template("resume_analysis.html", analysis=analysis)


# =========================================================
# SETTINGS
# =========================================================

@app.route("/settings", methods=["GET", "POST"])
def settings():

    if request.method == "POST":

        role = request.form.get("role", "Python Developer")
        level = request.form.get("level", "Easy")
        resume_text = request.form.get("resume", "").strip()

        # Optional file upload from settings
        if "resume_file" in request.files:

            extracted = read_resume_file(request.files["resume_file"])

            if extracted:
                resume_text = extracted

        # Use existing resume
        if not resume_text:
            resume_text = session.get("resume", "")

        # Save settings
        session["role"] = role
        session["level"] = level
        session["resume"] = resume_text

        # Generate questions
        try:
            questions = generate_questions(
                resume_text=resume_text,
                role=role,
                level=level
            )

        except Exception as e:

            print("Question generation error:", e)

            return f"""
            <h2>Question generation failed</h2>

            <p>{e}</p>

            <a href="/settings">
                Back to Settings
            </a>
            """

        # Convert string to list
        if isinstance(questions, str):
            questions = questions.splitlines()

        # Clean questions (remove numbering and duplicates)
        cleaned_questions = []
        seen = set()

        for question in questions:

            question = str(question).strip()

            if not question:
                continue

            question = re.sub(r"^\d+[.)]\s*", "", question).strip()

            key = question.lower()

            if key not in seen:
                seen.add(key)
                cleaned_questions.append(question)

        questions = cleaned_questions

        if not questions:

            return """
            <h2>
                No questions were generated.
            </h2>

            <a href="/settings">
                Try Again
            </a>
            """

        # Start interview
        session["questions"] = questions
        session["current_q_index"] = 0
        session["answers_eval"] = []
        session["total_score"] = 0
        session["total_questions"] = len(questions)
        session["interview_saved"] = False

        return redirect(url_for("interview"))

    return render_template("settings.html", resume=session.get("resume", ""))


# =========================================================
# INTERVIEW
# =========================================================

@app.route("/interview", methods=["GET", "POST"])
def interview():

    questions = session.get("questions", [])
    q_index = session.get("current_q_index", 0)

    if not questions or q_index >= len(questions):
        return redirect(url_for("result"))

    current_question = questions[q_index]

    # Answer submission
    if request.method == "POST":

        user_answer = request.form.get("answer", "").strip()

        # Evaluate answer
        try:
            eval_res = evaluate_interview_answer(current_question, user_answer)

        except Exception as e:

            print("Evaluation error:", e)

            # Do not record a fake 0/10 when the AI provider fails.
            eval_res = (
                "Evaluation unavailable. No score was recorded because "
                "OpenRouter could not evaluate this answer. Please try again."
            )

        # Save evaluation
        evaluations = session.get("answers_eval", [])

        evaluations.append({
            "question": current_question,
            "answer": user_answer,
            "evaluation": eval_res
        })

        session["answers_eval"] = evaluations

        # Extract score
        marks = 0.0

        try:
            for line in eval_res.splitlines():

                if "Score:" in line:

                    score_text = line.split("Score:", 1)[1]
                    score_text = score_text.split("/", 1)[0].strip()
                    marks = float(score_text)
                    break

        except Exception as e:
            print("Score extraction error:", e)
            marks = 0.0

        # Add score
        old_score = session.get("total_score", 0)

        if "Score:" in eval_res:
            session["total_score"] = float(old_score) + marks

        # Next question
        session["current_q_index"] = q_index + 1

        if session["current_q_index"] >= len(questions):
            return redirect(url_for("result"))

        return redirect(url_for("interview"))

    # Display question
    return render_template(
        "interview.html",
        question=current_question,
        q_num=q_index + 1,
        total_q=len(questions),
        role=session.get("role", "Python Developer"),
        level=session.get("level", "Easy")
    )


# =========================================================
# RESULT
# =========================================================

@app.route("/result")
def result():

    evaluations = session.get("answers_eval", [])
    role = session.get("role", "Python Developer")
    level = session.get("level", "Easy")
    total_score = session.get("total_score", 0)
    total_questions = len(evaluations)

    # Save interview history
    records = session.get("interview_records", [])
    interview_saved = session.get("interview_saved", False)

    if evaluations and not interview_saved:

        records.append({
            "role": role,
            "level": level,
            "score": round(float(total_score), 1),
            "total_questions": total_questions,
            "date": str(date.today())
        })

        session["interview_records"] = records
        session["interview_saved"] = True

    # Closing message
    try:
        closing = make_closing_message(total_score)

    except Exception:
        closing = "You have completed the interview. Review the feedback and keep practising."

    return render_template(
        "result.html",
        evaluations=evaluations,
        score=total_score,
        role=role,
        level=level,
        closing=closing
    )


# =========================================================
# NEW INTERVIEW
# =========================================================

@app.route("/new_interview")
def new_interview():

    session["questions"] = []
    session["answers_eval"] = []
    session["current_q_index"] = 0
    session["total_score"] = 0
    session["total_questions"] = 0
    session["interview_saved"] = False

    return redirect(url_for("settings"))


# =========================================================
# COMMUNICATION COACH
# =========================================================

@app.route("/communication")
def communication():

    # Start a fresh communication session
    session["communication_history"] = []

    return render_template("communication.html")


# =========================================================
# COMMUNICATION CHAT
# =========================================================

@app.route("/communication_chat", methods=["POST"])
@app.route("/api/communication", methods=["POST"])
def communication_chat_route():

    try:

        data = request.get_json()

        if not data:
            return jsonify({"reply": "Please send a message."}), 400

        user_message = data.get("message", "").strip()

        if not user_message:
            return jsonify({"reply": "Please type or speak something."}), 400

        history = session.get("communication_history", [])

        # OpenRouter AI response
        reply = communication_chat(user_message, history)

        history.append({"role": "user", "message": user_message})
        history.append({"role": "assistant", "message": reply})

        session["communication_history"] = history

        return jsonify({"reply": reply})

    except Exception as e:

        print("Communication error:", e)

        return jsonify({
            "reply": "Sorry, communication coach is unavailable right now."
        }), 500


# =========================================================
# COMMUNICATION RESULT PAGE (opened by the HTML link)
# =========================================================

@app.route("/communication/result", methods=["GET"])
def communication_result_page():

    history = session.get("communication_history", [])

    if not history:
        feedback = "No conversation was recorded yet. Return to Communication Coach and practise a short conversation first."
    else:
        try:
            feedback = communication_result(history)
        except Exception as e:
            print("Communication result page error:", e)
            feedback = "Feedback could not be generated right now. Check that OPENROUTER_API_KEY is configured and try again."

    return render_template(
        "communication_result.html",
        feedback=feedback,
        history=history
    )


# =========================================================
# COMMUNICATION RESULT (JSON API)
# =========================================================

@app.route("/communication_result", methods=["POST"])
def communication_result_route():

    try:

        history = session.get("communication_history", [])

        if not history:
            return jsonify({"feedback": "No conversation was recorded."})

        feedback = communication_result(history)

        return jsonify({"feedback": feedback})

    except Exception as e:

        print("Communication result error:", e)

        return jsonify({
            "feedback": "Unable to generate communication feedback."
        }), 500


# =========================================================
# CLEAR COMMUNICATION
# =========================================================

@app.route("/communication/clear", methods=["POST"])
def clear_communication():

    session["communication_history"] = []

    return jsonify({"message": "Communication history cleared."})


# =========================================================
# APTITUDE
# =========================================================

@app.route("/aptitude")
def aptitude():

    return render_template(
        "aptitude.html",
        questions=session.get("aptitude_questions", []),
        difficulty=session.get("aptitude_difficulty", "Medium"),
        error=None
    )


# =========================================================
# START APTITUDE TEST
# =========================================================

@app.route("/aptitude/start", methods=["POST"])
def aptitude_start():

    difficulty = request.form.get("difficulty", "Medium")

    try:
        questions = build_aptitude_test(
            difficulty=difficulty,
            count=5,
            previous_questions=[]
        )

        if not questions:
            raise RuntimeError("No aptitude questions were generated.")

        session["aptitude_questions"] = questions
        session["aptitude_difficulty"] = difficulty
        session["aptitude_score"] = 0

        return render_template(
            "aptitude.html",
            questions=questions,
            difficulty=difficulty,
            error=None
        )

    except Exception as e:
        print("Aptitude start error:", e)

        return render_template(
            "aptitude.html",
            questions=[],
            difficulty=difficulty,
            error="Unable to generate aptitude questions. Please make sure Ollama is running."
        )


# =========================================================
# APTITUDE RESULT
# =========================================================

@app.route("/aptitude/result", methods=["POST"])
def aptitude_result():
    """Score the submitted aptitude quiz and render a self-contained result page."""
    questions = session.get("aptitude_questions", [])
    difficulty = session.get("aptitude_difficulty", "Medium")

    if not questions:
        return redirect(url_for("aptitude"))

    def clean(value):
        return re.sub(r"\s+", " ", str(value or "")).strip().casefold()

    def option_items(raw_options):
        # Supports options stored as a list or as {A: text, B: text, ...}.
        if isinstance(raw_options, dict):
            return [(str(k), str(v)) for k, v in raw_options.items()]
        if isinstance(raw_options, list):
            items = []
            for i, option in enumerate(raw_options):
                if isinstance(option, dict):
                    key = str(option.get("key", option.get("label", chr(65 + i))))
                    value = str(option.get("text", option.get("value", option.get("option", ""))))
                else:
                    key, value = chr(65 + i), str(option)
                items.append((key, value))
            return items
        return []

    score = 0
    results = []

    for index, question in enumerate(questions):
        options = option_items(question.get("options", question.get("choices", [])))
        selected_raw = request.form.get(f"q{index}", "")
        correct_raw = question.get("answer", question.get("correct_answer", question.get("correct", "")))

        # A submitted radio value may be A/B/C/D or the full option text.
        selected_display = selected_raw
        for key, text in options:
            if clean(selected_raw) in {clean(key), clean(text)}:
                selected_display = text
                break

        # Correct answers may be a letter, full option text, or a numbered option.
        correct_display = str(correct_raw or "")
        for opt_index, (key, text) in enumerate(options):
            if clean(correct_raw) in {clean(key), clean(text), clean(opt_index + 1), clean(f"option {key}")}:
                correct_display = text
                break

        is_correct = bool(selected_raw) and clean(selected_display) == clean(correct_display)
        if is_correct:
            score += 1

        results.append({
            "question": question.get("question", question.get("text", f"Question {index + 1}")),
            "selected": selected_display if selected_raw else "Not answered",
            "correct": correct_display or "Not available",
            "is_correct": is_correct,
            "explanation": question.get("explanation", question.get("solution", "")),
        })

    total = len(questions)
    percentage = round((score / total) * 100) if total else 0
    session["aptitude_score"] = score

    # FIX: clear old questions so the next test gets NEW questions
    session.pop("aptitude_questions", None)

    return render_template(
        "aptitude_result.html",
        results=results,
        score=score,
        total=total,
        percentage=percentage,
        difficulty=difficulty,
    )


# =========================================================
# CLEAR APTITUDE TEST
# =========================================================

@app.route("/aptitude/clear")
def aptitude_clear():

    session.pop("aptitude_questions", None)
    session.pop("aptitude_score", None)
    session.pop("aptitude_difficulty", None)

    return redirect(url_for("aptitude"))


# =========================================================
# RUN APP
# =========================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )