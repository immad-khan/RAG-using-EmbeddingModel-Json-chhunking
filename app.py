import streamlit as st
import requests
import json

st.set_page_config(page_title="AI Parser RAG", layout="wide")
st.title("🤖 AI Parser with RAG Chat")
st.markdown("Upload a PDF to extract data, then chat with your documents using AI.")

# Initialize session state for chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "documents_loaded" not in st.session_state:
    st.session_state.documents_loaded = False

# ============================================
# SECTION 1: PDF Upload and Extraction
# ============================================
st.header("📄 Step 1: Upload & Extract PDF")
st.markdown("Upload a single PDF file to extract and save its data as JSON.")

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file and st.button("🚀 Extract & Save"):
    with st.spinner("Processing PDF..."):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}

        try:
            response = requests.post("http://localhost:8000/parse", files=files)
            response.raise_for_status()  
            result = response.json()

            saved_file = result.get("saved_file", "Unknown")
            vectors_stored = result.get("vectors_stored", 0)
            
            st.success(f"✅ Extraction Complete!\n\n📁 JSON saved to: `{saved_file}`\n\n🔍 Vectors stored in Chroma: {vectors_stored}")
            
            st.subheader("📊 Extracted Data")
            extracted_data = result.get("data", {})
            st.json(extracted_data)
            
            st.session_state.documents_loaded = True
            
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot reach backend. Is FastAPI running on port 8000?")
        except requests.exceptions.RequestException as e:
            st.error(f"❌ Error: {str(e)}")

# ============================================
# SECTION 2: RAG Chat Interface
# ============================================
st.header("💬 Step 2: Chat with Your Documents (RAG)")
st.markdown("Ask questions about your uploaded documents. The chatbot uses RAG to retrieve relevant context.")

# Create columns for chat input
col1, col2 = st.columns([4, 1])

with col1:
    user_message = st.text_input(
        "Ask a question about your documents:",
        placeholder="E.g., What is the main topic? What information is available?",
        disabled=not st.session_state.documents_loaded
    )

with col2:
    send_button = st.button("📤 Send", disabled=not st.session_state.documents_loaded)

# Handle chat submission
if send_button and user_message:
    with st.spinner("🔍 Retrieving context and generating response..."):
        try:
            payload = {
                "query": user_message,
                "top_k": 3
            }
            
            response = requests.post("http://localhost:8000/chat", json=payload)
            response.raise_for_status()
            result = response.json()
            
            # Add to chat history
            st.session_state.chat_history.append({
                "user": user_message,
                "assistant": result.get("response", "No response"),
                "context_used": result.get("context_used", 0)
            })
            
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot reach backend. Is FastAPI running on port 8000?")
        except requests.exceptions.RequestException as e:
            st.error(f"❌ Error: {str(e)}")

# Display chat history
if st.session_state.chat_history:
    st.subheader("💭 Conversation History")
    
    for i, message in enumerate(st.session_state.chat_history):
        with st.chat_message("user"):
            st.write(message["user"])
        
        with st.chat_message("assistant"):
            st.write(message["assistant"])
            st.caption(f"📚 Context retrieved: {message['context_used']} document(s)")
        
        st.divider()
    
    # Clear chat history button
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()
        except Exception as e:
            st.error(f"Error: {e}")