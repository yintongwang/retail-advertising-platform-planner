from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Retail Ads Planner", page_icon="📊", layout="wide")

preview_path = Path(__file__).parent / "index.html"
preview_html = preview_path.read_text(encoding="utf-8")
components.html(preview_html, height=2600, scrolling=True)
