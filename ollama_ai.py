import json
import math
import os
import random
import re
import threading
import time
from difflib import SequenceMatcher
from fractions import Fraction

import requests

# =========================================================
# OLLAMA SETTINGS
# =========================================================

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_TIMEOUT = 60

BANK_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "aptitude_bank.json"
)
HISTORY_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "aptitude_history.json"
)
HISTORY_MAX = 400    # remembers the last 400 questions shown (all users, survives restarts)
BANK_MIN = 12        # refill when the bank has fewer questions than this
BANK_BATCH = 25      # how many questions to generate per refill
SIMILARITY = 0.75    # above this = treated as a duplicate

TOPICS = [
    "Percentages", "Profit and Loss", "Time and Work",
    "Time Speed Distance", "Ratio and Proportion", "Averages",
    "Simple Interest", "Compound Interest", "Permutation and Combination",
    "Probability", "Number Series", "Ages", "Mixtures and Alligation",
    "Boats and Streams", "Pipes and Cisterns", "Trains",
]
LEVELS = ["easy", "medium", "hard"]

_bank = []
_bank_lock = threading.Lock()
_started = False
_history = []
_deck = []
_deck_lock = threading.Lock()
_filling = False
_last_user_call = 0.0
_next_fill_ok = 0.0     # back-off timestamp when Ollama is unavailable


# =========================================================
# BASIC OLLAMA REQUEST
# =========================================================

def ask_ollama(
    prompt,
    max_tokens=200,
    temperature=0.2,
    json_mode=False,
    background=False
):
    """
    background=True is used by the question-bank filler.
    Normal (user) calls are never delayed by it.
    """

    global _last_user_call

    if not background:
        _last_user_call = time.time()

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": 2048,
            "top_k": 40,
            "top_p": 0.9
        }
    }

    if json_mode:
        payload["format"] = "json"

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=OLLAMA_TIMEOUT
        )

        response.raise_for_status()

        return response.json().get("response", "").strip()

    except requests.exceptions.Timeout:
        print("Ollama took too long to respond.")
        return ""

    except requests.exceptions.ConnectionError:
        print("Cannot connect to Ollama. Make sure Ollama is running.")
        return ""

    except Exception as e:
        print("Ollama Error:", e)
        return ""

    finally:

        if not background:
            _last_user_call = time.time()


# =========================================================
# COMMUNICATION COACH
# =========================================================

def communication_chat(user_message, history):

    conversation = ""

    for item in history[-6:]:

        role = item.get("role", "")
        message = item.get("message", "")

        conversation += f"{role}: {message}\n"

    prompt = f"""
You are an English communication coach.

Help the user improve spoken English.

Use simple English.
Correct important grammar mistakes.
Ask ONE new follow-up question. Do not repeat earlier questions.
Keep the answer short.

Conversation:
{conversation}

User:
{user_message}

Reply naturally.
"""

    _start_once()

    return ask_ollama(
        prompt,
        max_tokens=150,
        temperature=0.6
    )


def communication_result(history):

    conversation = ""

    for item in history[-10:]:

        role = item.get("role", "")
        message = item.get("message", "")

        conversation += f"{role}: {message}\n"

    prompt = f"""
Analyze this English interview conversation.

Give:
1. Grammar
2. Vocabulary
3. Sentence Formation
4. Communication
5. Confidence
6. Main Mistakes
7. Improvement Tips
8. Overall Score /10

Keep it short.

Conversation:
{conversation}
"""

    return ask_ollama(
        prompt,
        max_tokens=250,
        temperature=0.3
    )


# =========================================================
# PARSE APTITUDE QUESTION (text format, kept for compatibility)
# =========================================================

def parse_aptitude_question(text):

    if not text:
        return None

    question_match = re.search(
        r"QUESTION\s*:\s*(.*?)(?=\n\s*A\)|\n\s*ANSWER\s*:)",
        text,
        re.IGNORECASE | re.DOTALL
    )

    options_match = re.search(
        r"A\)\s*(.*?)"
        r"\n\s*B\)\s*(.*?)"
        r"\n\s*C\)\s*(.*?)"
        r"\n\s*D\)\s*(.*?)"
        r"(?=\n\s*ANSWER\s*:)",
        text,
        re.IGNORECASE | re.DOTALL
    )

    answer_match = re.search(
        r"ANSWER\s*:\s*([ABCD])",
        text,
        re.IGNORECASE
    )

    explanation_match = re.search(
        r"EXPLANATION\s*:\s*(.*)$",
        text,
        re.IGNORECASE | re.DOTALL
    )

    if not question_match or not options_match or not answer_match:
        return None

    question = question_match.group(1).strip()

    options = [
        options_match.group(1).strip(),
        options_match.group(2).strip(),
        options_match.group(3).strip(),
        options_match.group(4).strip()
    ]

    answer_letter = answer_match.group(1).upper()
    answer_index = ord(answer_letter) - ord("A")

    explanation = ""

    if explanation_match:
        explanation = explanation_match.group(1).strip()

    return {
        "question": question,
        "options": options,
        "answer": options[answer_index],
        "answer_letter": answer_letter,
        "explanation": explanation
    }


# =========================================================
# HELPERS
# =========================================================

def _norm(text):
    return re.sub(r"\W+", " ", str(text).lower()).strip()


def _level(difficulty):
    d = str(difficulty or "").strip().lower()
    return d if d in LEVELS else "medium"


def _prev_texts(previous_questions):
    out = []
    for p in previous_questions or []:
        if isinstance(p, dict):
            p = p.get("question", "")
        if p:
            out.append(str(p))
    return out


def _is_duplicate(text, pool):
    t = _norm(text)
    for p in pool:
        n = _norm(p)
        if t == n:
            return True
        sm = SequenceMatcher(None, t, n)
        if sm.quick_ratio() > SIMILARITY and sm.ratio() > SIMILARITY:
            return True
    return False


def _make_item(question, options, idx, explanation, topic, level):
    return {
        "question": question,
        "options": options,
        "answer": options[idx],
        "answer_letter": "ABCD"[idx],
        "explanation": explanation,
        "topic": topic,
        "level": level
    }


# =========================================================
# INSTANT QUESTION GENERATOR (no AI needed, random numbers)
# Answers are calculated by code, so they are always correct.
# =========================================================

def _build(correct, wrongs, fmt):

    uniq = []

    for w in wrongs:
        if w != correct and w not in uniq:
            if not isinstance(w, (int, float)) or w > 0:
                uniq.append(w)
        if len(uniq) == 3:
            break

    values = uniq + [correct]
    random.shuffle(values)

    return [fmt(v) for v in values], values.index(correct)


def _around(correct, step):
    deltas = [-2, -1, 1, 2, 3, -3]
    random.shuffle(deltas)
    return [correct + d * step for d in deltas]


def _t_discount(s):
    price = random.choice(range(300, 1000 * s + 1, 100))
    d = random.choice([10, 15, 20, 25, 30])
    item = random.choice(["shirt", "watch", "bag", "pair of shoes", "headphone", "jacket"])
    sp = price * (100 - d) // 100
    q = f"A {item} is marked at ₹{price}. A discount of {d}% is given. What is the selling price?"
    e = f"Discount = {d}% of {price} = ₹{price - sp}. Selling price = {price} - {price - sp} = ₹{sp}."
    return "Percentages", q, sp, _around(sp, price * 5 // 100), "₹{:g}".format, e


def _t_ratio(s):
    a = random.randint(2, 7)
    b = a + random.randint(1, 4)
    k = random.randint(4, 12 * s)
    q = f"The ratio of boys to girls in a class is {a}:{b}. If there are {a * k} boys, how many girls are there?"
    e = f"{a} parts = {a * k}, so 1 part = {k}. Girls = {b} x {k} = {b * k}."
    return "Ratio and Proportion", q, b * k, _around(b * k, k), "{:g}".format, e


def _t_average(s):
    avg = random.randint(20, 40 * s + 20)
    d = [random.randint(-5, 5) for _ in range(3)]
    d.append(-sum(d))
    nums = [avg + x for x in d]
    random.shuffle(nums)
    q = f"The average of the numbers {', '.join(map(str, nums))} is:"
    e = f"Sum = {sum(nums)}. Average = {sum(nums)} / 4 = {avg}."
    return "Averages", q, avg, _around(avg, 2), "{:g}".format, e


def _t_speed(s):
    speed = random.choice(range(30, 30 + 10 * s * 5 + 1, 5))
    t = random.randint(2, 8)
    q = f"A car covers {speed * t} km in {t} hours. What is its average speed?"
    e = f"Speed = Distance / Time = {speed * t} / {t} = {speed} km/h."
    return "Time Speed Distance", q, speed, _around(speed, 5), "{:g} km/h".format, e


def _t_profit(s):
    cp = random.choice(range(200, 1000 * s + 1, 100))
    p = random.choice([10, 15, 20, 25, 30, 40])
    sp = cp * (100 + p) // 100
    q = f"An article bought for ₹{cp} is sold for ₹{sp}. What is the profit percentage?"
    e = f"Profit = {sp} - {cp} = ₹{sp - cp}. Profit % = {sp - cp}/{cp} x 100 = {p}%."
    return "Profit and Loss", q, p, _around(p, 5), "{:g}%".format, e


def _t_increase(s):
    old = 20 * random.randint(5, 25 * s)
    p = random.choice([10, 20, 25, 30, 40, 50])
    new = old * (100 + p) // 100
    q = f"A number is increased from {old} to {new}. What is the percentage increase?"
    e = f"Increase = {new - old}. Percentage increase = {new - old}/{old} x 100 = {p}%."
    return "Percentages", q, p, _around(p, 5), "{:g}%".format, e


_WORK = [(10, 15, 6), (12, 24, 8), (20, 30, 12), (15, 30, 10), (6, 12, 4),
         (8, 24, 6), (10, 40, 8), (9, 18, 6), (20, 60, 15), (30, 60, 20),
         (12, 36, 9), (24, 40, 15)]


def _t_work(s):
    x, y, z = random.choice(_WORK)
    if random.random() < 0.5:
        x, y = y, x
    q = (f"A can finish a work in {x} days and B can finish it in {y} days. "
         f"Working together, in how many days will they finish the work?")
    e = f"Together in one day: 1/{x} + 1/{y} = {x + y}/{x * y}. Days = {x * y}/{x + y} = {z}."
    return "Time and Work", q, z, _around(z, 1 if z < 10 else 2), "{:g} days".format, e


def _t_simple_interest(s):
    p = 500 * random.randint(2, 10 * s)
    r = random.choice([5, 8, 10, 12])
    t = random.randint(2, 5)
    si = p * r * t // 100
    q = f"What is the simple interest on ₹{p} at {r}% per annum for {t} years?"
    e = f"SI = P x R x T / 100 = {p} x {r} x {t} / 100 = ₹{si}."
    return "Simple Interest", q, si, _around(si, max(10, si // 5)), "₹{:g}".format, e


def _t_compound(s):
    p = 100 * random.randint(5, 30 * s)
    r = random.choice([10, 20])
    ci = p * 21 // 100 if r == 10 else p * 44 // 100
    q = f"Find the compound interest on ₹{p} at {r}% per annum for 2 years (compounded annually)."
    e = (f"Amount = {p} x (1 + {r}/100)^2. Compound interest = "
         f"{p} x {'0.21' if r == 10 else '0.44'} = ₹{ci}.")
    return "Compound Interest", q, ci, _around(ci, max(5, ci // 8)), "₹{:g}".format, e


def _t_series(s):
    start = random.randint(2, 20)
    if s >= 2 and random.random() < 0.4:
        r = random.choice([2, 3])
        seq = [start * r ** i for i in range(6)]
        step, e = seq[5] // 4, f"Each term is multiplied by {r}. Next term = {seq[4]} x {r} = {seq[5]}."
    else:
        d = random.randint(2, 9)
        seq = [start + d * i for i in range(6)]
        step, e = d, f"Each term increases by {d}. Next term = {seq[4]} + {d} = {seq[5]}."
    q = f"Find the next number in the series: {', '.join(map(str, seq[:5]))}, ?"
    return "Number Series", q, seq[5], _around(seq[5], max(1, step)), "{:g}".format, e


def _t_ages(s):
    total = 2 * random.randint(15, 30 * s + 10)
    diff = 2 * random.randint(1, 6)
    elder = (total + diff) // 2
    q = (f"The sum of the ages of two brothers is {total} years and the difference "
         f"between their ages is {diff} years. What is the age of the elder brother?")
    e = f"Elder = (sum + difference) / 2 = ({total} + {diff}) / 2 = {elder} years."
    return "Ages", q, elder, _around(elder, 2), "{:g} years".format, e


def _t_train(s):
    kmph = random.choice([36, 54, 72, 90])
    ms = kmph * 5 // 18
    t = random.randint(4, 20)
    q = f"A train {ms * t} m long runs at {kmph} km/h. In how many seconds will it cross a pole?"
    e = f"Speed = {kmph} x 5/18 = {ms} m/s. Time = {ms * t} / {ms} = {t} seconds."
    return "Trains", q, t, _around(t, 2), "{:g} seconds".format, e


def _t_probability(s):
    r = random.randint(2, 9)
    b = random.randint(2, 9)
    correct = Fraction(r, r + b)
    wrongs = [Fraction(b, r + b), Fraction(r, r + b + 1), Fraction(r + 1, r + b),
              Fraction(r + 1, r + b + 2), Fraction(r + 2, r + b + 3)]
    q = (f"A bag has {r} red balls and {b} blue balls. One ball is picked at random. "
         f"What is the probability that it is red?")
    e = f"Probability = favourable / total = {r}/{r + b}" + (
        f" = {correct.numerator}/{correct.denominator}." if correct.denominator != r + b else ".")
    fmt = lambda v: f"{v.numerator}/{v.denominator}"
    return "Probability", q, correct, wrongs, fmt, e



def _t_boat(s):
    b = random.choice(range(8, 20, 2))
    st = random.randint(1, 4)
    t = random.randint(2, 5)
    d = (b + st) * t
    q = (f"A boat's speed in still water is {b} km/h and the stream flows at {st} km/h. "
         f"How many hours will it take to go {d} km downstream?")
    e = f"Downstream speed = {b} + {st} = {b + st} km/h. Time = {d} / {b + st} = {t} hours."
    return "Boats and Streams", q, t, _around(t, 1), "{:g} hours".format, e


_PIPES = [(6, 12, 12), (10, 15, 30), (4, 12, 6), (6, 9, 18),
          (5, 10, 10), (3, 6, 6), (4, 6, 12), (12, 24, 24)]


def _t_pipes(s):
    x, y, z = random.choice(_PIPES)
    q = (f"A pipe can fill a tank in {x} hours and another pipe can empty it in {y} hours. "
         f"If both are opened together, how many hours will it take to fill the tank?")
    e = f"Net work in 1 hour = 1/{x} - 1/{y} = {y - x}/{x * y}. Time = {x * y}/{y - x} = {z} hours."
    return "Pipes and Cisterns", q, z, _around(z, 1 if z < 10 else 2), "{:g} hours".format, e


def _t_percent_of(s):
    n = 20 * random.randint(10, 30 * s)
    p = random.choice([20, 25, 30, 35, 40, 45, 55, 60])
    girls = n * p // 100
    q = f"In a school of {n} students, {p}% are girls. How many boys are there?"
    e = f"Girls = {p}% of {n} = {girls}. Boys = {n} - {girls} = {n - girls}."
    return "Percentages", q, n - girls, _around(n - girls, max(2, n * 5 // 100)), "{:g}".format, e


_LCM = [(4, 6), (6, 8), (8, 12), (9, 12), (10, 15), (12, 18), (15, 20), (6, 10), (14, 21), (12, 16)]


def _t_lcm(s):
    a, b = random.choice(_LCM)
    l = a * b // math.gcd(a, b)
    q = f"Two bells ring every {a} minutes and every {b} minutes. After how many minutes will they ring together again?"
    e = f"The LCM of {a} and {b} is {l}, so they ring together after {l} minutes."
    return "LCM and HCF", q, l, _around(l, max(2, l // 6)), "{:g} minutes".format, e


def _t_comb(s):
    n = random.randint(6, 14)
    r = random.choice([2, 3])
    c = math.comb(n, r)
    q = f"In how many ways can a committee of {r} people be chosen from {n} people?"
    e = f"Ways = C({n},{r}) = {c}."
    return "Permutation and Combination", q, c, _around(c, max(2, c // 6)), "{:g}".format, e


def _t_rect(s):
    l = random.randint(8, 12 * s + 12)
    b = random.randint(4, l - 1)
    q = f"The perimeter of a rectangle is {2 * (l + b)} m and its length is {l} m. What is its area?"
    e = f"Perimeter = 2(l + b), so b = {l + b} - {l} = {b} m. Area = {l} x {b} = {l * b} sq m."
    return "Mensuration", q, l * b, _around(l * b, max(3, b)), "{:g} sq m".format, e


_SHARES = [(2, 3), (3, 2), (1, 3), (3, 5), (2, 5), (1, 4), (3, 4)]


def _t_partner(s):
    i, j = random.choice(_SHARES)
    k = random.randint(2, 9)
    total = (i + j) * k * 100
    share = i * k * 100
    q = (f"A and B invest ₹{i * 1000} and ₹{j * 1000} in a business for the same period. "
         f"If the total profit is ₹{total}, what is A's share?")
    e = f"Ratio of investment = {i}:{j}. A's share = {i}/{i + j} x {total} = ₹{share}."
    return "Partnership", q, share, _around(share, max(50, share // 6)), "₹{:g}".format, e


# (function, minimum level number: 1=easy, 2=medium, 3=hard)
_TEMPLATES = [
    (_t_discount, 1), (_t_ratio, 1), (_t_average, 1), (_t_speed, 1),
    (_t_profit, 1), (_t_increase, 1), (_t_work, 1), (_t_simple_interest, 1),
    (_t_series, 1), (_t_train, 2), (_t_ages, 2), (_t_probability, 2),
    (_t_compound, 2),
    (_t_boat, 1), (_t_percent_of, 1), (_t_lcm, 1), (_t_rect, 1),
    (_t_pipes, 2), (_t_comb, 2), (_t_partner, 2),
]


def _next_template(s):
    """Shuffled deck: every question type is used once before any type repeats."""

    global _deck

    allowed = [fn for fn, m in _TEMPLATES if s >= m]

    with _deck_lock:
        _deck = [f for f in _deck if f in allowed]
        if not _deck:
            _deck = allowed[:]
            random.shuffle(_deck)
        return _deck.pop()


def _programmatic_question(level, avoid_norm, skip_templates=()):

    s = {"easy": 1, "medium": 2, "hard": 3}[level]

    for attempt in range(60):

        fn = _next_template(s)

        # never use the same question type twice in one test
        if fn.__name__ in skip_templates and attempt < 30:
            continue

        topic, q, correct, wrongs, fmt, expl = fn(s)

        if _norm(q) in avoid_norm:
            continue

        options, idx = _build(correct, wrongs, fmt)

        if len(options) != 4 or len(set(options)) != 4:
            continue

        item = _make_item(q, options, idx, expl, topic, level)
        item["template"] = fn.__name__
        return item

    return None


# =========================================================
# AI QUESTION BANK (filled in the background)
# =========================================================

def _save_bank():
    try:
        with open(BANK_FILE, "w", encoding="utf-8") as f:
            json.dump(_bank, f, ensure_ascii=False)
    except Exception as e:
        print("Bank save error:", e)


def _load_bank():
    if os.path.exists(BANK_FILE):
        try:
            with open(BANK_FILE, encoding="utf-8") as f:
                data = json.load(f)
            with _bank_lock:
                _bank.extend(data)
        except Exception as e:
            print("Bank load error:", e)


def _llm_question(topic, level):

    seed = random.randint(1, 999999)

    prompt = (
        f"Create ONE {level} placement-exam aptitude MCQ on '{topic}'.\n"
        f"Use unusual numbers and a fresh real-life context. Variation id: {seed}.\n"
        "Exactly 4 distinct options and exactly one correct option. "
        "Double-check the arithmetic.\n"
        'Return ONLY JSON: {"question": "...", "options": ["...","...","...","..."], '
        '"answer_index": 0, "explanation": "short step-by-step solution"}\n'
        "answer_index is 0-3 (position of the correct option)."
    )

    raw = ask_ollama(
        prompt,
        max_tokens=320,
        temperature=1.0,
        json_mode=True,
        background=True
    )

    if not raw:
        return None

    try:
        data = json.loads(raw)
        q = str(data.get("question", "")).strip()
        opts = [str(o).strip() for o in data.get("options", [])]
        idx = int(data.get("answer_index"))
    except Exception:
        return None

    opts = [re.sub(r"^[A-Da-d][\).:]\s*", "", o) for o in opts]

    if len(q) < 15 or len(opts) != 4 or len(set(opts)) != 4 or not 0 <= idx <= 3:
        return None

    return _make_item(q, opts, idx, str(data.get("explanation", "")).strip(), topic, level)


def _fill_bank(n):

    global _filling, _next_fill_ok

    made, fails = 0, 0
    topics = TOPICS[:]
    random.shuffle(topics)

    try:

        while made < n and fails < 10:

            # Never slow down a user who is waiting for an answer
            while time.time() - _last_user_call < 15:
                time.sleep(1)

            item = _llm_question(
                topics[(made + fails) % len(topics)],
                random.choice(LEVELS)
            )

            if not item:
                fails += 1
                continue

            with _bank_lock:

                if _is_duplicate(item["question"], [b["question"] for b in _bank]):
                    fails += 1
                    continue

                _bank.append(item)
                _save_bank()

            made += 1

    finally:
        _filling = False
        if made == 0:
            _next_fill_ok = time.time() + 120


def _refill(n=BANK_BATCH):

    global _filling

    with _bank_lock:
        if _filling or time.time() < _next_fill_ok:
            return
        _filling = True

    threading.Thread(target=_fill_bank, args=(n,), daemon=True).start()


# =========================================================
# HISTORY (so a question is never shown twice, even after restart)
# =========================================================

def _load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, encoding="utf-8") as f:
                data = json.load(f)
            with _bank_lock:
                _history.extend(data[-HISTORY_MAX:])
        except Exception as e:
            print("History load error:", e)


def _remember(items):

    with _bank_lock:

        _history.extend(i["question"] for i in items)
        del _history[:-HISTORY_MAX]

        try:
            with open(HISTORY_FILE, "w", encoding="utf-8") as f:
                json.dump(_history, f, ensure_ascii=False)
        except Exception as e:
            print("History save error:", e)


def _start_once():
    """Runs on first use: loads the bank, warms up the model, fills the bank."""

    global _started

    if _started:
        return

    _started = True
    _load_bank()
    _load_history()

    def warm():
        ask_ollama("Hi", max_tokens=1, background=True)

    threading.Thread(target=warm, daemon=True).start()

    if len(_bank) < BANK_MIN * 2:
        _refill()


# Optional: you may call this from app.py, but it is not required.
start_background_fill = _start_once


def _take_from_bank(level, previous, k):

    taken = []

    with _bank_lock:

        random.shuffle(_bank)

        for same_level_only in (True, False):

            for item in list(_bank):

                if len(taken) >= k:
                    break

                if same_level_only and item.get("level") != level:
                    continue

                pool = previous + [t["question"] for t in taken]

                if _is_duplicate(item["question"], pool):
                    continue

                taken.append(item)
                _bank.remove(item)

        if taken:
            _save_bank()

        low = len(_bank) < BANK_MIN

    if low:
        _refill()

    return taken


# =========================================================
# BUILT-IN QUESTIONS (instant, never the same twice)
# =========================================================

def get_fallback_questions(difficulty="Medium"):

    level = _level(difficulty)
    avoid, out = set(), []

    for _ in range(8):
        item = _programmatic_question(level, avoid)
        if item:
            out.append(item)
            avoid.add(_norm(item["question"]))

    return out


# =========================================================
# APTITUDE GENERATOR (same name and arguments as before)
# =========================================================

def generate_aptitude_questions(
    difficulty="Medium",
    count=5,
    previous_questions=None
):

    level = _level(difficulty)

    _start_once()

    with _bank_lock:
        past = list(_history)

    given = _prev_texts(previous_questions)
    previous = given + past[-60:]          # similarity check (recent ones)

    # 1) up to 2 AI-written questions from the bank (instant)
    chosen = _take_from_bank(level, previous, min(2, count))

    # 2) the rest: calculated questions, every type different
    avoid = {_norm(p) for p in given + past} | {_norm(c["question"]) for c in chosen}
    used = {c.get("template") for c in chosen}

    while len(chosen) < count:

        item = _programmatic_question(level, avoid, used)

        if not item:
            break

        chosen.append(item)
        avoid.add(_norm(item["question"]))
        used.add(item["template"])

    random.shuffle(chosen)
    chosen = chosen[:count]

    _remember(chosen)

    print(f"Aptitude questions ready: {len(chosen)} (bank left: {len(_bank)})")

    return chosen[:count]


def generate_aptitude_question(
    difficulty="Medium",
    previous_questions=None
):
    """Returns ONE question as text in the old QUESTION/A)/ANSWER format."""

    items = generate_aptitude_questions(difficulty, 1, previous_questions)

    if not items:
        return ""

    q = items[0]

    return (
        "QUESTION:\n" + q["question"] + "\n"
        + "A) " + q["options"][0] + "\n"
        + "B) " + q["options"][1] + "\n"
        + "C) " + q["options"][2] + "\n"
        + "D) " + q["options"][3] + "\n"
        + "ANSWER:\n" + q["answer_letter"] + "\n"
        + "EXPLANATION:\n" + q["explanation"]
    )


def build_aptitude_test(
    difficulty="Medium",
    count=5,
    previous_questions=None
):

    return generate_aptitude_questions(
        difficulty=difficulty,
        count=count,
        previous_questions=previous_questions
    )