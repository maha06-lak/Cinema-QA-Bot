import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

prompt = "What are the main themes in the movie Parasite?"

print("Testing OpenAI...")
if os.getenv("OPENAI_API_KEY"):
    try:
        llm = ChatOpenAI(temperature=0.7)
        res = llm.invoke(prompt)
        print("OpenAI Success:", res.content[:50])
    except Exception as e:
        print("OpenAI Error:", e)
else:
    print("OpenAI Key not found")

print("\nTesting Groq...")
if os.getenv("GROQ_API_KEY"):
    try:
        llm = ChatGroq(model="llama3-8b-8192")
        res = llm.invoke(prompt)
        print("Groq Success:", res.content[:50])
    except Exception as e:
        print("Groq Error:", e)
else:
    print("Groq Key not found")

print("\nTesting Gemini...")
if os.getenv("GOOGLE_API_KEY"):
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")
        res = llm.invoke(prompt)
        print("Gemini Success:", res.content[:50])
    except Exception as e:
        print("Gemini Error:", e)
else:
    print("Gemini Key not found")
