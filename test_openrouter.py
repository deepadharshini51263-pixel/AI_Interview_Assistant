import os
import requests
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_FILE = os.path.join(BASE_DIR, ".env")

load_dotenv(ENV_FILE, override=True)

key = os.getenv("OPENROUTER_API_KEY")

print("ENV FILE:", ENV_FILE)
print("API KEY FOUND:", bool(key))

if not key:
    print("ERROR: OPENROUTER_API_KEY not found")
    exit()

url = "https://openrouter.ai/api/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {key}",
    "Content-Type": "application/json"
}

data = {
    "model": "openrouter/free",
    "messages": [
        {
            "role": "user",
            "content": "Say hello in simple English."
        }
    ]
}

try:
    response = requests.post(
        url,
        headers=headers,
        json=data,
        timeout=60
    )

    print("STATUS:", response.status_code)
    print("RESPONSE:", response.text)

except Exception as e:
    print("ERROR:", e)