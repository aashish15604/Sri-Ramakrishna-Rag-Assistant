"""
Streamlit UI for the Gospel of Sri Ramakrishna RAG assistant.
Uses the Dakshineshwar temple photo as background and the
Ramakrishna Mission logo instead of an emoji.
"""

import streamlit as st
import base64
from PIL import Image
from rag.chain import answer_question

logo = Image.open("assets/logo.jpg")


def set_background(image_path):
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: linear-gradient(rgba(253,246,233,0.88), rgba(247,236,216,0.88)),
                               url("data:image/webp;base64,{encoded}");
            background-size: cover;
            background-position: top center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        [data-testid="stHeader"] {{
            background-color: rgba(0,0,0,0);
        }}
        h1 {{ font-size: 2rem !important; color: #7a3b2e !important; font-family: Georgia, serif !important; }}
        .stCaption, p, label, .stMarkdown {{
            color: #4a3a2f !important;
        }}
        div[data-testid="stTextInput"] input {{
            background-color: #fffdf8 !important;
            border: 1px solid #d8c4a0 !important;
            border-radius: 8px !important;
            color: #3a2a1f !important;
        }}
        div.stButton > button {{
            background-color: #a8562f !important;
            color: #fffdf8 !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.5rem 1.5rem !important;
            font-weight: 600 !important;
        }}
        div.stButton > button:hover {{
            background-color: #8a4526 !important;
        }}
        h2, h3 {{
            color: #7a3b2e !important;
            font-family: Georgia, serif !important;
        }}
        div[data-testid="stExpander"] {{
            background-color: #fffdf8 !important;
            border: 1px solid #e0d0b0 !important;
            border-radius: 8px !important;
        }}
        div[data-testid="stAlert"] {{
            background-color: #fdeee0 !important;
            border: 1px solid #e0b080 !important;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


st.set_page_config(page_title="Gospel of Sri Ramakrishna â€” RAG Assistant", page_icon=logo)

set_background("assets/Dakshineshwar.webp")

col1, col2 = st.columns([1, 5])
with col1:
    st.image(logo, width=80)
with col2:
    st.title("The Gospel of Sri Ramakrishna")

st.caption("Ask questions grounded strictly in the text (Nikhilananda translation)")

question = st.text_input("Your question:", placeholder="What did the Master teach about devotion?")

with st.expander("Advanced settings"):
    decompose_mode = st.selectbox(
        "Answering mode",
        options=["auto", "always", "never"],
        index=0,
        help="Auto: decomposes only complex questions. Always: forces decomposition. Never: single-pass retrieval."
    )

if st.button("Ask") and question.strip():
    with st.spinner("Checking input and generating answer..."):
        result = answer_question(question, decompose=decompose_mode)

    if result["blocked"]:
        st.warning(result["answer"])
    else:
        st.subheader("Answer")
        st.write(result["answer"])

        with st.expander("How this was answered"):
            if result["was_decomposed"]:
                st.write("**Sub-questions used:**")
                for sq in result["sub_questions"]:
                    st.write(f"- {sq}")
            elif result["rewritten_query"]:
                st.write(f"**Search query used:** {result['rewritten_query']}")

        st.subheader("Sources")
        for src in result['sources']:
            st.write(f"- {src}")

