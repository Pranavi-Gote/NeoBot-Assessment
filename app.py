import streamlit as st
import os
from dotenv import load_dotenv

# Import our own tools (the ones we just built)
from models.llm import get_chatgroq_model
from utils.helper import get_pdf_text, perform_web_search
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# Load the password
load_dotenv()

def main():
    # 1. Setup the Page
    st.set_page_config(page_title="NeoStats AI Analyst", page_icon="📊", layout="wide")
    st.title("📊 NeoResearch Assistant")
    st.markdown("I can read your documents and search the web for you.")

    # 2. The Sidebar (Settings)
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Toggle: Short or Long Answer?
        response_mode = st.radio(
            "How should I answer?",
            ["Concise", "Detailed"],
            captions=["Short & Sweet", "Explain Everything"]
        )
        
        st.divider()
        
        # Upload PDFs
        st.subheader("📁 Upload Documents")
        uploaded_files = st.file_uploader("Drop PDFs here", type=['pdf'], accept_multiple_files=True)
        
        if st.button("Process Documents"):
            if uploaded_files:
                with st.spinner("Reading files..."):
                    # This calls our helper function to read the PDF
                    vector_store = get_pdf_text(uploaded_files)
                    st.session_state.vector_store = vector_store
                    st.success("I have read the documents!")
            else:
                st.warning("Please upload a file first.")

        st.divider()
        if st.button("🧹 Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    # 3. Initialize the Chat Logic
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Load the Brain
    try:
        chat_model = get_chatgroq_model()
    except Exception as e:
        st.error(f"Error loading model: {e}. Did you put the API Key in .env?")
        return

    # 4. Display Old Messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 5. Handle New Messages
    if prompt := st.chat_input("Ask me anything..."):
        
        # Show User Message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Prepare Context (Information)
        context_data = ""
        source_note = ""
        
        with st.spinner("Thinking..."):
            # A. Check Documents (RAG)
            if "vector_store" in st.session_state:
                retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 3})
                docs = retriever.invoke(prompt)
                context_data += "\n\n[From Documents]:\n" + "\n".join([d.page_content for d in docs])
                source_note += " (I used your PDFs)"
            
            # B. Check Web (Search)
            # If user asks for "latest", "news", or "live", we search the web
            if any(word in prompt.lower() for word in ["latest", "news", "current", "live", "price", "stock"]):
                web_results = perform_web_search(prompt)
                context_data += "\n\n[From Web Search]:\n" + web_results
                source_note += " (I searched the web)"

        # 6. Create the Prompt for the AI
        system_instruction = "You are a helpful assistant."
        if response_mode == "Concise":
            system_instruction += " Keep your answer very short and direct."
        else:
            system_instruction += " Give a detailed, full explanation."
        
        full_prompt = f"""
        {system_instruction}
        Use this information to answer the user:
        {context_data}
        
        Question: {prompt}
        """

        # 7. Get Answer
        with st.chat_message("assistant"):
            messages = [SystemMessage(content=full_prompt)]
            # Add history
            for msg in st.session_state.messages[-5:]:
                 if msg["role"] == "user": messages.append(HumanMessage(content=msg["content"]))
                 else: messages.append(AIMessage(content=msg["content"]))
            
            response = chat_model.invoke(messages)
            final_text = response.content + f"\n\n_{source_note}_" if source_note else response.content
            
            st.markdown(final_text)
            st.session_state.messages.append({"role": "assistant", "content": final_text})

if __name__ == "__main__":
    main()