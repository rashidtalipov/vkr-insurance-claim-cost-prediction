import streamlit as st

st.set_page_config(
    page_title="Workers Compensation ML",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = {
    "Проект": [
        st.Page("analysis_and_model.py", title="Анализ и модель", icon="📊"),
        st.Page("presentation.py", title="Презентация", icon="🎞️"),
    ]
}

pg = st.navigation(pages, position="sidebar", expanded=True)
pg.run()
