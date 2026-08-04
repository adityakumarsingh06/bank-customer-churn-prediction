import streamlit as st
import requests

# Streamlit UI
st.title("Smart ChatBot (Ollama Powered)")

user_input = st.text_input("You:")

def ask_ollama(prompt):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3",  # ya mistral/gemma etc
            "prompt": prompt,
            "stream": False
        }
    )
    return response.json()["response"]

if user_input:
    answer = ask_ollama(user_input)
    st.write("Bot:",answer)
    