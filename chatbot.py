from docx import Document
from googletrans import Translator
from rapidfuzz import fuzz
import string

# Translator init
translator = Translator()

# Function: remove punctuation
def remove_punctuation(text):
    return text.translate(str.maketrans('', '', string.punctuation))

# Load knowledge base
doc = Document('knowledge.docx')
qa_list = []

question = None

for para in doc.paragraphs:
    text = para.text.strip()
    if text.startswith("Q:"):
        question = text[2:].strip()
    elif text.startswith("A:"):
        answer = text[2:].strip()
        if question:
            qa_list.append((question, answer))
            question = None

# Chat loop
while True:
    user_input = input("You: ")

    if user_input.lower() in ["exit", "quit", "bye"]:
        print("Bot: Bye!")
        break

    # Translate to English + remove punctuation
    translated = translator.translate(user_input, dest='en')
    translated_text = remove_punctuation(translated.text.lower())

    best_score = 0
    best_answer = None

    # Find best matching question
    for q, a in qa_list:
        clean_q = remove_punctuation(q.lower())
        score = fuzz.partial_token_sort_ratio(translated_text, clean_q)
        if score > best_score:
            best_score = score
            best_answer = a

    # Reply if match found
    if best_score > 40:   # Threshold: 40
        print("Bot:", best_answer)
    else:
        print("Bot: Sorry, mujhe samajh nahi aaya.")
