import os
from google import genai

# Replace with your NEW Gemini API key
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
def evaluate_answer(question, answer):

    prompt = f"""
You are a professional HR interviewer.

Interview Question:
{question}

Candidate Answer:
{answer}

Evaluate the answer very strictly.

Rules:
1. If the answer is meaningless (example: "asdf", "bxfb", "123", random letters), give 0/10.
2. If the answer is unrelated to the question, give 0/10.
3. If the answer is too short (less than 10 words), give at most 3/10.
4. Give high marks only if the answer is correct, detailed, and relevant.
5. Be honest and strict like a real interviewer.

Return ONLY in this format:

Score: X/10

Correctness:
Communication:
Confidence:

Correct Answer:

Improvement Tips:
"""