import os
from langchain_groq import ChatGroq
from config.config import GROQ_API_KEY, LLM_MODEL_NAME

def get_chatgroq_model():
    # This connects to the Groq AI using your key
    try:
        groq_model = ChatGroq(
            api_key=GROQ_API_KEY,
            model_name=LLM_MODEL_NAME,
            temperature=0.3
        )
        return groq_model
    except Exception as e:
        raise RuntimeError(f"Failed to initialize Groq model: {str(e)}")