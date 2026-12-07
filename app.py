"""TAFS - Project 3 (Python Streamlit). Run: streamlit run app.py"""
import streamlit as st

from common import CSS

st.set_page_config(page_title="TAFS", page_icon="👟", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

pages = [
    st.Page("page_pca.py", title="PCA", default=True),
    st.Page("page_data1.py", title="Data 1", url_path="data1"),
    st.Page("page_data2.py", title="Data 2", url_path="data2"),
    st.Page("page_ai.py", title="AI", url_path="ai"),
]
nav = st.navigation(pages, position="top")   # only the open tab runs -> faster than st.tabs
st.markdown("<div style='font-size:1.9rem;font-weight:800;color:#5B3A9E;margin-bottom:4px'>TAFS</div>", unsafe_allow_html=True)
nav.run()
