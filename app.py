import streamlit as st
import requests
import os
from dotenv import load_dotenv

# LangSmith tracing
from langsmith import traceable

# Load environment variables
load_dotenv()

# ---------------------------
# LangSmith setup
# ---------------------------
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "CineAI"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")

# ---------------------------
# API Keys
# ---------------------------
OMDB_API_KEY = os.getenv("OMDB_API_KEY")

# ---------------------------
# Import LLMs
# ---------------------------
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

# ---------------------------
# Initialize LLMs (fallback list)
# ---------------------------
llms = []

if os.getenv("OPENAI_API_KEY"):
    llms.append(("OpenAI", ChatOpenAI(temperature=0.7)))

if os.getenv("GROQ_API_KEY"):
    llms.append(("Groq", ChatGroq(model="llama-3.1-8b-instant")))

if os.getenv("GOOGLE_API_KEY"):
    llms.append(("Gemini", ChatGoogleGenerativeAI(model="gemini-1.5-flash")))

# ---------------------------
# OMDb Fetch
# ---------------------------
@traceable(name="OMDb Fetch")
def get_movie(movie):
    url = "http://www.omdbapi.com/"
    params = {"t": movie, "apikey": OMDB_API_KEY}
    return requests.get(url, params=params).json()

# ---------------------------
# AI fallback
# ---------------------------
@traceable(name="LLM Fallback")
def ask_all_llms(prompt):
    errors = []
    for name, llm in llms:
        try:
            res = llm.invoke(prompt)
            if res and res.content:
                return res.content
        except Exception as e:
            errors.append(f"**{name} Error:** `{str(e)[:200]}...`")
            continue
    
    error_msg = "❌ All AI models failed\n\n" + "\n\n".join(errors)
    return error_msg

# ---------------------------
# Main chatbot logic
# ---------------------------
@traceable(name="Chatbot Pipeline")
def chatbot(user_input):
    data = get_movie(user_input)

    # OMDb success
    if data.get("Response") == "True":
        response = f"""
🎬 {data['Title']} ({data['Year']})
⭐ IMDb: {data['imdbRating']}
🎭 Actors: {data['Actors']}
📝 Plot: {data['Plot']}
"""
        return response, "🎬 OMDb API"

    # AI fallback
    prompt = f"""
User asked: {user_input}

Answer about movies or actors clearly.
"""
    response = ask_all_llms(prompt)
    return response, "🤖 AI Model (Groq / OpenAI / Gemini)"

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="🎬 CineAI", layout="wide")

st.title("🎬 CineAI - Smart Cinema Chatbot")
st.markdown("Multi-LLM + OMDb + LangSmith Tracking")

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_model" not in st.session_state:
    st.session_state.last_model = ""

# Input box
user_input = st.chat_input("Ask about movies or actors...")

if user_input:
    st.session_state.messages.append(("user", user_input))

    response, model_used = chatbot(user_input)

    st.session_state.messages.append(("assistant", response))
    st.session_state.last_model = model_used

# Display chat
for role, msg in st.session_state.messages:
    with st.chat_message(role):
        st.markdown(msg)

# ---------------------------
# MODEL USED DISPLAY (BOTTOM)
# ---------------------------
if st.session_state.last_model:
    st.markdown("---")
    st.markdown(f"### 🧠 Response generated using: {st.session_state.last_model}")