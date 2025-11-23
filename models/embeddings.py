from langchain_huggingface import HuggingFaceEmbeddings

def get_embedding_model():
    # This uses a free model to turn text into numbers
    model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return model