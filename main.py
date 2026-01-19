
from dotenv import load_dotenv
load_dotenv()

import os
import requests
from pypdf import PdfReader

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
PDF_PATH = "doc.pdf"   

if not DEEPSEEK_API_KEY:
    raise RuntimeError("DEEPSEEK_API_KEY not found. Check your .env file.")

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def build_prompt(pdf_text, question):
    return f"""
You are an expert assistant.

Answer ONLY using the PDF content below.
If the answer is not present, say:
"Answer not found in the document."

PDF CONTENT:
{pdf_text}

QUESTION:
{question}
"""
def ask_deepseek(prompt):

    url = "https://api.deepseek.com/chat/completions"

    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.2,
        "max_tokens": 800
    }

    response = requests.post(url, headers=headers, json=payload)


    if response.status_code != 200:
        print("STATUS CODE:", response.status_code)
        print("RESPONSE TEXT:", response.text)
        response.raise_for_status()

    return response.json()["choices"][0]["message"]["content"]

if __name__ == "__main__":
    question = input("Enter your question: ")

    pdf_text = extract_text_from_pdf(PDF_PATH)
    prompt = build_prompt(pdf_text, question)

    answer = ask_deepseek(prompt)

    print("\n ANSWER : \n")
    print(answer)
