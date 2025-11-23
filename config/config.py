import os
from dotenv import load_dotenv

# This loads the password from the .env file
load_dotenv()

# We get the key
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# NEW MODEL NAME (The old one was deleted by Groq)
LLM_MODEL_NAME = "llama-3.3-70b-versatile"