import ollama

MODEL = "phi3"


def ask_ai(prompt):
    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


def welcome_message(role, level):

    prompt = f"""
    Welcome the candidate to the AI Interview Preparation Assistant.

    Role: {role}
    Difficulty: {level}

    Give a short, professional welcome message in 2-3 sentences.
    """

    return ask_ai(prompt)


def get_next_question(resume, role, level, question_number, previous_questions):

    prompt = f"""
    You are an expert technical interviewer.

    Resume:
    {resume}

    Job Role:
    {role}

    Difficulty:
    {level}

    This is question number {question_number}.

    Previous Questions:
    {previous_questions}

    Generate ONE new interview question only.

    Do not repeat previous questions.

    Return only the question.
    """

    return ask_ai(prompt)


def evaluate_answer(question, answer):

    prompt = f"""
    You are an interview evaluator.

    Question:
    {question}

    Candidate Answer:
    {answer}

    Give exactly this format:

    Score: X/10

    Strengths:
    - ...

    Weaknesses:
    - ...

    Suggestions:
    - ...
    """

    return ask_ai(prompt)


def closing_message(score):

    prompt = f"""
    Candidate scored {score} marks.

    Give a professional interview closing message with motivation.
    """

    return ask_ai(prompt)