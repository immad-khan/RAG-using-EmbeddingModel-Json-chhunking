import streamlit as st
import requests
import json

st.title("AI Parser - PDF Upload")
st.markdown("Upload a single PDF file to extract and save its data as JSON.")

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file and st.button("Extract & Save"):
    with st.spinner("Processing PDF..."):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}

        try:
            response = requests.post("http://localhost:8000/parse", files=files)
            response.raise_for_status()  
            result = response.json()

            saved_file = result.get("saved_file", "Unknown")
            st.success(f"✅ Extraction Complete!\n\nJSON saved to: `{saved_file}`")
            
            st.subheader("Extracted Data")
            extracted_data = result.get("data", {})
            st.json(extracted_data)
            
        except requests.exceptions.RequestException as e:
            st.error(f"❌ Error: {str(e)}")

        except requests.exceptions.ConnectionError:
            st.error("Cannot reach backend. Is FastAPI running on port 8000?")
        except Exception as e:
            st.error(f"Error: {e}")