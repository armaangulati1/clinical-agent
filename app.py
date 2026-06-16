import os, requests, streamlit as st
API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.title("💊 Clinical Drug-Safety Agent")
task = st.text_area("Paste a patient note or question:")
if st.button("Run") and task.strip():
    with st.spinner("Agent working..."):
        out = requests.post(f"{API_URL}/run", json={"task": task}, timeout=180).json()
    st.markdown(out["answer"])
    with st.expander("🔧 Tools the agent used"):
        for name, drug in out["tools_called"]:
            st.write(f"- `{name}`({drug})")
