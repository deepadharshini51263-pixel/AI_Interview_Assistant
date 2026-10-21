import os
import requests
from dotenv import load_dotenv

# =========================================================
# LOAD ENVIRONMENT
# =========================================================

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Free router
MODEL = "openrouter/free"


# =========================================================
# BASIC OPENROUTER REQUEST
# =========================================================

def ask_openrouter(messages):

    if not OPENROUTER_API_KEY:
        raise ValueError(
            "OPENROUTER_API_KEY not found in .env file."
        )

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://127.0.0.1:5000",
        "X-Title": "AI Interview Preparation Assistant"
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.7
    }

    try:

        response = requests.post(
            OPENROUTER_URL,
            headers=headers,
            json=payload,
            timeout=90
        )

        print("OpenRouter Status:", response.status_code)

        # -------------------------------------------------
        # HTTP ERROR
        # -------------------------------------------------

        if response.status_code != 200:

            print("OpenRouter Error Response:")
            print(response.text)

            response.raise_for_status()

        data = response.json()

        print("OpenRouter Model Used:", data.get("model"))

        # -------------------------------------------------
        # CHECK CHOICES
        # -------------------------------------------------

        choices = data.get("choices")

        if not choices:
            print("OpenRouter returned no choices.")
            print("Full response:", data)

            raise ValueError(
                "OpenRouter did not return an AI response."
            )

        message = choices[0].get("message", {})

        # -------------------------------------------------
        # GET CONTENT SAFELY
        # -------------------------------------------------

        content = message.get("content")

        # Some providers may return content as a list
        if isinstance(content, list):

            parts = []

            for item in content:

                if isinstance(item, dict):

                    text = item.get("text")

                    if text:
                        parts.append(str(text))

            content = "\n".join(parts)

        # -------------------------------------------------
        # HANDLE NONE / EMPTY CONTENT
        # -------------------------------------------------

        if content is None:

            print("OpenRouter returned NULL content.")
            print("Message:", message)

            # Try refusal if available
            refusal = message.get("refusal")

            if refusal:
                return str(refusal).strip()

            raise ValueError(
                "OpenRouter returned an empty AI response."
            )

        content = str(content).strip()

        if not content:

            raise ValueError(
                "OpenRouter returned a blank AI response."
            )

        return content

    except requests.exceptions.RequestException as e:

        print("OpenRouter request error:", e)

        raise


# =========================================================
# COMMUNICATION CHAT
# =========================================================

def communication_chat(user_message, history=None):

    history = history or []

    messages = [
        {
            "role": "system",
            "content": """
You are a friendly English Communication Coach.

You are helping a college student prepare for IT interviews.

Rules:

1. Use simple English.
2. Speak naturally like a friendly interviewer.
3. Ask only one question at a time.
4. Correct important grammar mistakes politely.
5. Encourage the student.
6. Keep replies short and natural.
7. Ask a useful follow-up question.
8. Do not give very long explanations.
9. Help the student improve interview communication.
"""
        }
    ]

    # -----------------------------------------------------
    # ADD PREVIOUS CONVERSATION
    # -----------------------------------------------------

    for item in history:

        role = item.get("role")
        message = item.get("message", "")

        if not message:
            continue

        if role == "user":

            messages.append({
                "role": "user",
                "content": message
            })

        elif role == "assistant":

            messages.append({
                "role": "assistant",
                "content": message
            })

    # -----------------------------------------------------
    # CURRENT MESSAGE
    # -----------------------------------------------------

    messages.append({
        "role": "user",
        "content": user_message
    })

    return ask_openrouter(messages)


# =========================================================
# COMMUNICATION RESULT
# =========================================================

def communication_result(history):

    if not history:

        return "No communication practice was recorded."

    conversation_lines = []

    for item in history:

        role = item.get("role", "")
        message = item.get("message", "")

        if message:

            conversation_lines.append(
                f"{role}: {message}"
            )

    conversation = "\n".join(conversation_lines)

    messages = [

        {
            "role": "system",
            "content": """
You are an English communication interviewer.

Analyze the student's communication practice.

Give the result in this format:

Grammar:
Vocabulary:
Sentence Formation:
Communication:
Confidence:
Main Mistakes:
Improvement Tips:
Overall Score: X/10

Be honest but encouraging.

Use simple English.
"""
        },

        {
            "role": "user",
            "content":
                "Analyze this communication practice:\n\n"
                + conversation
        }

    ]

    return ask_openrouter(messages)


# =========================================================
# RESUME-BASED INTERVIEW QUESTIONS
# =========================================================

def generate_interview_questions(
    resume_text,
    role,
    difficulty,
    previous_questions=None,
    count=5
):

    previous_questions = previous_questions or []

    previous_text = "\n".join(
        previous_questions
    )

    prompt = f"""
You are an expert technical interviewer.

Generate technical interview questions for a college student.

Candidate Resume:
{resume_text}

Target Role:
{role}

Difficulty:
{difficulty}

Previously Asked Questions:
{previous_text}

Requirements:

- Generate exactly {count} questions.
- Questions must be based on the resume.
- Questions must match the selected role.
- Questions must match the difficulty level.
- Do not repeat previous questions.
- Prefer questions about skills, projects and technologies mentioned in the resume.
- Avoid generic questions when resume information is available.
- Return ONLY the questions.
- Use one question per line.
- Number them from 1 to {count}.
"""

    messages = [

        {
            "role": "system",
            "content":
                "You are a professional technical interviewer."
        },

        {
            "role": "user",
            "content": prompt
        }

    ]

    response = ask_openrouter(messages)

    questions = []

    for line in response.splitlines():

        line = line.strip()

        if not line:
            continue

        # Remove numbering such as:
        # 1.
        # 1)
        # 1 -
        import re

        line = re.sub(
            r"^\d+\s*[\.\)\-:]\s*",
            "",
            line
        )

        line = line.strip()

        if not line:
            continue

        # Remove duplicate questions
        if line.lower() not in [
            q.lower() for q in questions
        ]:

            questions.append(line)

    # -----------------------------------------------------
    # Remove previously asked questions
    # -----------------------------------------------------

    previous_lower = [
        q.strip().lower()
        for q in previous_questions
    ]

    questions = [
        q for q in questions
        if q.lower() not in previous_lower
    ]

    return questions[:count]