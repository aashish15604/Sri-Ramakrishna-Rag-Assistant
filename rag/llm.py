"""
LLM module.
Wraps the Groq API (Llama 3) using LangChain, loading the API key
from the .env file.
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env file")

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="llama-3.3-70b-versatile",
        temperature=0
    )
    return llm


if __name__ == "__main__":
    llm = get_llm()
    response = llm.invoke("Say hello in one short sentence.")
    print(response.content)
