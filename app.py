"""The web page. Run by Streamlit."""
import streamlit as st

from agent import run_research

st.set_page_config(page_title="AI Research Agent", page_icon="🔎")
st.title("AI Research Agent")
st.write("Enter a topic and the agent will search the web and write a report.")

# The key is read from Streamlit's secrets, never from the code
try:
    api_key = st.secrets["GROQ_API_KEY"]
except (KeyError, FileNotFoundError):
    st.error("Add GROQ_API_KEY in your app's Settings, under Secrets.")
    st.stop()

topic = st.text_input("Research topic", placeholder="e.g. Solar energy in Pakistan")

if st.button("Write report", type="primary"):
    if not topic.strip():
        st.warning("Type a topic first.")
    else:
        try:
            with st.spinner("Researching. This can take a minute or two..."):
                st.session_state.report = run_research(topic.strip(), api_key)
        except Exception as error:
            st.session_state.pop("report", None)
            st.error(f"Something went wrong: {error}")

# session_state keeps the report on screen after you click Download
if "report" in st.session_state:
    st.markdown(st.session_state.report)
    st.download_button(
        "Download report",
        data=st.session_state.report,
        file_name="research_report.md",
        mime="text/markdown",
    )
