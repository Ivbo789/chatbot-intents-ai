import csv
import random
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

DATA_PATH = Path(__file__).parent / "data.csv"

STOP_WORDS = {
    "се", "ти", "ли", "е", "ми", "ме", "да", "на", "за", "от", "с", "в", "и",
    "is", "it", "a", "an", "the", "to", "of", "in", "on", "for", "me", "my",
}

RESPONSES = {
    "greeting": {
        "bg": [
            "Здравей! С какво мога да ти помогна днес?",
            "Привет! Питай ме каквото пожелаеш на български или английски.",
        ],
        "en": [
            "Hello! How can I help you today?",
            "Hey there! Feel free to ask me anything in English or Bulgarian.",
        ],
    },
    "how_are_you": {
        "bg": [
            "Супер съм, готов да смятам косинусови сходства! Ти как си?",
            "Всичко е наред — алгоритмите ми работят на пълни обороти!",
        ],
        "en": [
            "I'm doing great and ready to compute some cosine similarities! How about you?",
            "Everything is running smoothly on my end!",
        ],
    },
    "bot_identity": {
        "bg": [
            "Аз съм прост чатбот с намерения (intents). Векторизирам въпроса ти с TF-IDF (думи + символни n-грами) и търся най-сходната фраза!",
            "Казвам се IntentBot. Мога да разказвам вицове, факти, да давам съвети и да ти казвам колко е часът.",
        ],
        "en": [
            "I'm a simple intent-based chatbot. I vectorize your message with TF-IDF (words + char n-grams) and match it using cosine similarity!",
            "I'm IntentBot! I can tell jokes, share fun facts, give study tips, or check the current time and date.",
        ],
    },
    "joke": {
        "bg": [
            "Защо програмистите бъркат Хелоуин и Коледа? Защото Oct 31 == Dec 25!",
            "Какво казва една матрица на друга? „Много си ми близка — косинусовото ни сходство е 1!“",
            "Програмист влиза в асансьор и натиска етаж 0.",
        ],
        "en": [
            "Why do programmers confuse Halloween and Christmas? Because Oct 31 == Dec 25!",
            "Why did the programmer quit their job? Because they didn't get arrays.",
            "There are 10 types of people in the world: those who understand binary, and those who don't.",
        ],
    },
    "fun_fact": {
        "bg": [
            "Знаеше ли, че октоподите имат три сърца и синя кръв?",
            "Първата компютърна „буболечка“ (bug) е била истински молец, намерен в компютър през 1947 г.!",
            "На Венера един ден е по-дълъг от една година.",
        ],
        "en": [
            "Did you know octopuses have three hearts and blue blood?",
            "The very first computer 'bug' was an actual moth found inside a relay in 1947!",
            "A single day on Venus is longer than a full year on Venus.",
        ],
    },
    "advice": {
        "bg": [
            "Пробвай техниката Помодоро: 25 минути фокусирано учене и 5 минути почивка без телефон.",
            "Най-добрият начин да научиш нещо ново е да го обясниш на някой друг с прости думи.",
        ],
        "en": [
            "Try the Pomodoro technique: 25 minutes of focused work followed by a 5-minute break.",
            "The best way to master a topic is to explain it out loud in simple words.",
        ],
    },
    "thanks": {
        "bg": [
            "Моля, винаги насреща!",
            "Радвам се, че помогнах!",
        ],
        "en": [
            "You're welcome! Happy to help!",
            "No problem at all!",
        ],
    },
    "goodbye": {
        "bg": [
            "Довиждане! Пожелавам ти успешен ден!",
            "Чао! Ще се видим следващия път.",
        ],
        "en": [
            "Goodbye! Have a great day!",
            "See you later!",
        ],
    },
}

FALLBACK_RESPONSES = {
    "bg": "Не съм сигурен какво имаш предвид. Опитай да префразираш въпроса или погледни примерните теми вляво!",
    "en": "I'm not quite sure I understand that. Try rephrasing, or check the sample topics in the sidebar!",
}


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zа-я0-9\s]", " ", text)
    tokens = [w for w in text.split() if w not in STOP_WORDS]
    return " ".join(tokens)


def detect_language(text: str) -> str:
    return "bg" if re.search(r"[а-яА-Я]", text) else "en"


@st.cache_resource
def load_model():
    intents, raw_texts, clean_texts = [], [], []
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            intents.append(row["intent"])
            raw_texts.append(row["text"])
            clean_texts.append(preprocess_text(row["text"]))

    vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])
    matrix = vectorizer.fit_transform(clean_texts)
    return intents, raw_texts, vectorizer, matrix


def predict_intent(user_text: str, threshold: float):
    intents, raw_texts, vectorizer, matrix = load_model()
    lang = detect_language(user_text)
    cleaned = preprocess_text(user_text)

    if not cleaned:
        return "unknown", 0.0, "-", lang, FALLBACK_RESPONSES[lang]

    query_vec = vectorizer.transform([cleaned])
    similarities = cosine_similarity(query_vec, matrix)[0]
    best_idx = int(np.argmax(similarities))
    best_score = float(similarities[best_idx])

    if best_score < threshold:
        return "unknown", best_score, raw_texts[best_idx], lang, FALLBACK_RESPONSES[lang]

    intent = intents[best_idx]

    if intent == "time_date":
        now = datetime.now()
        if lang == "bg":
            reply = f"В момента часът е **{now.strftime('%H:%M')}**, а датата е **{now.strftime('%d.%m.%Y')}**."
        else:
            reply = f"The current time is **{now.strftime('%H:%M')}** and today's date is **{now.strftime('%d.%m.%Y')}**."
    else:
        reply = random.choice(RESPONSES[intent][lang])

    return intent, best_score, raw_texts[best_idx], lang, reply


# --- Streamlit UI ---
st.set_page_config(page_title="Intent Chatbot (TF-IDF)", page_icon="🤖", layout="centered")

st.title("🤖 Intent-Based Chatbot (BG / EN)")
st.caption("Векторизация на въпроси с TF-IDF (думи + символни n-грами) и косинусово сходство")

with st.sidebar:
    st.header("⚙️ Model Inspector")
    threshold = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.80,
        value=0.25,
        step=0.05,
        help="Minimum cosine similarity required to accept an intent.",
    )

    if "last_debug" in st.session_state:
        dbg = st.session_state.last_debug
        st.subheader("Last Prediction")
        st.write(f"**Language:** `{dbg['lang'].upper()}`")
        st.write(f"**Predicted Intent:** `{dbg['intent']}`")
        st.write(f"**Cosine Similarity:** `{dbg['score']:.3f}`")
        st.progress(min(max(dbg["score"], 0.0), 1.0))
        st.write(f"**Closest Example:** _{dbg['matched_phrase']}_")

    st.divider()
    st.subheader("💡 Try asking:")
    st.markdown(
        "- *Здравей! / Hello!*\n"
        "- *Кой си ти? / Who are you?*\n"
        "- *Колко е часът? / What time is it?*\n"
        "- *Разкажи ми виц / Tell me a joke*\n"
        "- *Кажи интересен факт / Fun fact*\n"
        "- *Дай ми съвет / Study tip*"
    )

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Здравей! Питай ме нещо на български или английски. / Hi! Ask me something in English or Bulgarian.",
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Напиши съобщение / Type a message..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    intent, score, matched_phrase, lang, reply = predict_intent(prompt, threshold)
    st.session_state.last_debug = {
        "lang": lang,
        "intent": intent,
        "score": score,
        "matched_phrase": matched_phrase,
    }

    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)