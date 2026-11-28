import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Hindi Text Summarizer",
    page_icon="📝",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model_name = "ai4bharat/indicbart"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

tokenizer, model = load_model()

# ---------------- HEADER ----------------
st.markdown(
    "<h1 style='text-align:center;color:#0066cc;'>Hindi Text Summarizer</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;'>Paste Hindi text and get a short, meaningful summary</p>",
    unsafe_allow_html=True
)

# ---------------- TEXT INPUT ----------------
input_text = st.text_area(
    "📝 Enter Hindi Text",
    height=180,
    placeholder="यहाँ अपना हिंदी कंटेंट पेस्ट करें..."
)

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "📂 Upload File",
    type=["txt"]
)

if uploaded_file:
    input_text = uploaded_file.read().decode("utf-8")

# ---------------- SUMMARIZE FUNCTION ----------------
def summarize(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    summary_ids = model.generate(
        inputs["input_ids"],
        max_length=150,
        min_length=40,
        num_beams=4,
        early_stopping=True
    )

    return tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

# ---------------- BUTTON ----------------
if st.button("✨ Summarize"):
    if not input_text.strip():
        st.warning("⚠️ Please enter some Hindi text")
    else:
        with st.spinner("Summarizing..."):
            summary = summarize(input_text)

        st.success("✅ Summary Generated")
        st.text_area("📌 Summary Output", summary, height=150)

        # -------- SAVE HISTORY --------
        if "history" not in st.session_state:
            st.session_state.history = []

        st.session_state.history.append(summary)

# ---------------- HISTORY ----------------
st.markdown("---")
st.subheader("📜 Summary History")

if "history" in st.session_state and st.session_state.history:
    for i, item in enumerate(st.session_state.history, 1):
        st.markdown(f"**{i}.** {item}")
else:
    st.info("No history yet")

# ---------------- FOOTER ----------------
st.markdown(
    "<p style='text-align:center;opacity:0.6;'></p>",
    unsafe_allow_html=True
)

