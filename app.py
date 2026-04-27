import streamlit as st
import requests

st.title("AI Parser for CV, ID, Invoice")

doc_type = st.sidebar.selectbox("Document Type", ["CV", "ID Card", "Invoice"])
uploaded_file = st.file_uploader(f"Upload {doc_type}", type=["pdf", "png", "jpg", "jpeg"])

if uploaded_file and st.button("Extract Data"):
    with st.spinner("Processing..."):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        data = {"doc_type": doc_type}

        try:
            response = requests.post("http://localhost:8000/parse", files=files, data=data)
            response.raise_for_status()  
            result = response.json()

            st.success("Extraction Complete!")
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Raw JSON")
                st.json(result)
            with col2:
                st.subheader("Key Details")
                if isinstance(result, dict):
                    for key, value in result.items():
                        st.write(f"**{key}:** {value}")
                else:
                    st.write(result)

        except requests.exceptions.ConnectionError:
            st.error("Cannot reach backend. Is FastAPI running on port 8000?")
        except Exception as e:
            st.error(f"Error: {e}")