import io
import re
from typing import List, Dict

import streamlit as st
from pypdf import PdfReader
from docx import Document
from pptx import Presentation
from google import genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="StudyMate AI", page_icon="📚", layout="wide")

st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#081225 0%,#101d3a 55%,#17143b 100%); color:#f5f7ff;}
[data-testid="stSidebar"] {background:#0b1530;}
.hero {padding:26px;border:1px solid #354d82;border-radius:20px;background:linear-gradient(110deg,#132b52,#211b55);}
.hero h1 {font-size:2.5rem;margin:0;color:#fff;}
.hero p {color:#cbd8ff;font-size:1.05rem;margin-bottom:0;}
.smallmuted {color:#aebce0;}
.stButton>button {border-radius:10px;font-weight:700;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>📚 StudyMate AI</h1><p>Your college materials. Your AI tutor. Exam-ready answers with traceable sources.</p></div>', unsafe_allow_html=True)
st.write("Upload your own course materials, ask questions, and create a focused five-day revision plan.")

with st.sidebar:
    st.header("⚙️ Gemini setup")

    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = ""

    if not api_key:
        api_key = st.text_input("Gemini API key", type="password")

    model_name = st.text_input("Gemini model", value="gemini-3.8-flash")
    st.caption("Your API key is used only for this running session.")
    st.divider()
    st.markdown("**Privacy note**")
    st.caption("Use sample/course materials only. Do not upload personal, patient, or confidential data.")



st.markdown("""
<style>

/* Main page background */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #F7F9FE !important;
    color: #172554 !important;
}

/* Main content area */
[data-testid="stMain"] .block-container {
    background: #F7F9FE !important;
}

/* All normal text and descriptions */
.stApp p,
.stApp label,
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stCaptionContainer"] p,
.stApp li {
    color: #334155 !important;
}

/* Headings */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #17365D !important;
    font-weight: 700 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #EAF1FB !important;
}

[data-testid="stSidebar"] * {
    color: #243B5A !important;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #243B5A !important;
}

.stTabs [aria-selected="true"] {
    color: #2563EB !important;
}

/* Input boxes */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
    background: #FFFFFF !important;
    color: #172554 !important;
    -webkit-text-fill-color: #172554 !important;
    caret-color: #172554 !important;
    border: 1px solid #B8C9E2 !important;
    border-radius: 9px !important;
}

/* Placeholder */
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #64748B !important;
    opacity: 1 !important;
}

/* Buttons */
.stButton button {
    background: #2563EB !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
}

.stButton button p {
    color: #FFFFFF !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
    padding: 10px !important;
}

/* Dividers */
hr {
    border-color: #CBD5E1 !important;
}

</style>
""", unsafe_allow_html=True)

def extract_file(uploaded_file) -> List[Dict]:
    name = uploaded_file.name
    data = uploaded_file.getvalue()
    ext = name.lower().split(".")[-1]
    items = []
    if ext == "pdf":
        reader = PdfReader(io.BytesIO(data))
        for i, page in enumerate(reader.pages, start=1):
            txt = page.extract_text() or ""
            if txt.strip():
                items.append({"text": txt, "source": name, "location": f"page {i}"})
    elif ext == "pptx":
        prs = Presentation(io.BytesIO(data))
        for i, slide in enumerate(prs.slides, start=1):
            texts = [shape.text for shape in slide.shapes if hasattr(shape, "text_frame") and shape.text.strip()]
            txt = "\n".join(texts)
            if txt.strip():
                items.append({"text": txt, "source": name, "location": f"slide {i}"})
    elif ext == "docx":
        doc = Document(io.BytesIO(data))
        for i, para in enumerate(doc.paragraphs, start=1):
            if para.text.strip():
                items.append({"text": para.text, "source": name, "location": f"paragraph {i}"})
        for ti, table in enumerate(doc.tables, start=1):
            rows = [" | ".join(cell.text for cell in row.cells) for row in table.rows]
            if rows:
                items.append({"text": "\n".join(rows), "source": name, "location": f"table {ti}"})
    elif ext in ("txt", "md"):
        txt = data.decode("utf-8", errors="ignore")
        items.append({"text": txt, "source": name, "location": "text file"})
    return items

def split_chunks(items: List[Dict], max_chars=1400):
    chunks = []
    for item in items:
        text = re.sub(r"\s+", " ", item["text"]).strip()
        if not text:
            continue
        # Keep a source location attached to every chunk.
        for start in range(0, len(text), max_chars - 180):
            piece = text[start:start + max_chars]
            chunks.append({**item, "text": piece})
    return chunks

def retrieve(question, chunks, top_k=6):
    corpus = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1,2))
    matrix = vectorizer.fit_transform(corpus + [question])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    order = scores.argsort()[::-1][:top_k]
    return [(chunks[i], float(scores[i])) for i in order if scores[i] > 0]

def gemini_answer(key, model, prompt):
    client = genai.Client(api_key=key)
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text or "Gemini returned an empty response. Please try again."

if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "uploaded_names" not in st.session_state:
    st.session_state.uploaded_names = []

tab1, tab2, tab3 = st.tabs(["💬 Ask your material", "🗓️ 5-day revision plan", "📊 How it works"])

with tab1:
    st.subheader("1. Upload your course materials")
    files = st.file_uploader("Choose PDF, PPTX, DOCX, TXT or Markdown files", type=["pdf","pptx","docx","txt","md"], accept_multiple_files=True)
    if st.button("Process uploaded materials", type="primary"):
        if not files:
            st.warning("Upload at least one file first.")
        else:
            all_items = []
            errors = []
            for f in files:
                try:
                    all_items.extend(extract_file(f))
                except Exception as e:
                    errors.append(f"{f.name}: {e}")
            st.session_state.chunks = split_chunks(all_items)
            st.session_state.uploaded_names = [f.name for f in files]
            if st.session_state.chunks:
                st.success(f"Processed {len(files)} file(s) into {len(st.session_state.chunks)} searchable sections.")
            else:
                st.error("No readable text was found. Scanned PDFs may need OCR before upload.")
            for err in errors:
                st.error(err)

    if st.session_state.uploaded_names:
        st.caption("Loaded: " + ", ".join(st.session_state.uploaded_names))
    st.divider()
    st.subheader("2. Ask a question")
    question = st.text_area("Example: Explain Bayesian Network components for 8 marks.", height=90)
    if st.button("Get source-grounded answer", type="primary", key="ask"):
        if not api_key:
            st.error("Enter your Gemini API key in the sidebar.")
        elif not st.session_state.chunks:
            st.error("Upload and process your materials first.")
        elif not question.strip():
            st.warning("Type a question first.")
        else:
            matches = retrieve(question, st.session_state.chunks)
            if not matches:
                st.warning("Not covered: I could not find relevant text in your uploaded materials.")
            else:
                context = "\n\n".join(
                    f"[SOURCE {i+1}: {c['source']}, {c['location']}]\n{c['text']}"
                    for i, (c, score) in enumerate(matches)
                )
                prompt = f"""You are StudyMate AI, a careful college exam study assistant.
Answer ONLY using the source excerpts below. Do not use outside knowledge or invent facts.
If the excerpts do not contain enough information, begin with exactly: NOT COVERED IN UPLOADED MATERIALS.
If sources disagree, clearly show each version and cite both sources; do not silently choose one.
Write in clear student-friendly language. If the question asks for marks, format the answer appropriately.
Cite claims inline using [filename, page/slide/paragraph/table].
Question: {question}

SOURCE EXCERPTS:
{context}
"""
                with st.spinner("Searching your materials and asking Gemini..."):
                    try:
                        answer = gemini_answer(api_key, model_name, prompt)
                        st.markdown("### Answer")
                        st.markdown(answer)
                        st.markdown("### Retrieved source sections")
                        for c, score in matches:
                            with st.expander(f"{c['source']} — {c['location']}  | relevance {score:.2f}"):
                                st.write(c["text"])
                    except Exception as e:
                        st.error(f"Gemini request failed: {e}")

with tab2:
    st.subheader("Build your five-day revision plan")
    st.write("Upload lecture slides, notes and previous papers in the first tab, then enter your exam details.")
    subject = st.text_input("Subject name", placeholder="e.g., Artificial Intelligence")
    exam_date = st.text_input("Exam date / time remaining", placeholder="e.g., In 5 days")
    weak_topics = st.text_area("Topics you find difficult (optional)", placeholder="e.g., Bayesian networks, planning...")
    daily_hours = st.slider("Hours available per day", 1, 10, 4)
    if st.button("Generate my revision plan", type="primary"):
        if not api_key:
            st.error("Enter your Gemini API key in the sidebar.")
        elif not st.session_state.chunks:
            st.error("Upload and process your materials first.")
        elif not subject.strip():
            st.warning("Enter the subject name.")
        else:
            all_context = "\n\n".join(
                f"[{c['source']}, {c['location']}] {c['text']}" for c in st.session_state.chunks[:45]
            )
            prompt = f"""You are a revision planner. Use ONLY the uploaded college material below.
Create a practical five-day plan for the subject {subject}. Exam timing: {exam_date or 'in five days'}.
Student weak topics: {weak_topics or 'not specified'}. Available study time: {daily_hours} hours/day.
Identify recurring/high-priority topics ONLY when evidence from uploaded past papers/material is visible.
Do not invent exam weightage or past-paper patterns. If past papers are absent, say so.
For each day provide: topics, a realistic time split, active-recall task, and a short self-test.
Mention any important syllabus gaps or contradictions.
UPLOADED MATERIAL:
{all_context}
"""
            with st.spinner("Gemini is building your revision plan..."):
                try:
                    st.markdown(gemini_answer(api_key, model_name, prompt))
                except Exception as e:
                    st.error(f"Gemini request failed: {e}")

with tab3:
    st.subheader("Our AI pipeline")
    st.markdown("""
    1. **Upload:** Student uploads college PDFs, PowerPoints, Word notes and text files.
    2. **Extract:** Python extracts text and preserves page/slide/paragraph locations.
    3. **Retrieve:** TF-IDF ranks the most relevant sections for the student's question.
    4. **Generate:** Gemini receives only the retrieved college content and the question.
    5. **Ground:** The prompt requires citations, flags source conflicts and says NOT COVERED when evidence is missing.
    6. **Plan:** Gemini uses the uploaded materials and past papers to draft a five-day revision schedule.

    **Important limitation:** This MVP extracts selectable text. Scanned/image-only PDFs need OCR, and source citations point to the page/slide/paragraph that was extracted—not a guarantee that every sentence on that page supports the answer. Always verify before an exam.
    """)
    st.info("AI is central to the product: Gemini generates the answer and revision plan. TF-IDF is the local retrieval step that selects relevant evidence.")
