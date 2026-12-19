# StudyMate AI

**Your College Materials. Your AI Tutor.**

A hackathon MVP for problem statement **3.1 — Five Days Before the Exam**.

## Features
- Upload PDF, PPTX, DOCX, TXT and Markdown course material.
- Ask questions using only uploaded material.
- Retrieve relevant excerpts with page/slide/paragraph locations.
- Gemini-generated answers with source-grounding instructions.
- Explicitly flags missing coverage and source disagreements when detected.
- Gemini-generated five-day revision plan based on uploaded content and past papers.

## Tech stack
- Python + Streamlit
- Google Gemini API (`google-genai`)
- TF-IDF retrieval (`scikit-learn`)
- pypdf, python-docx, python-pptx

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. Get a Gemini API key from Google AI Studio.
5. Paste the key into the app's Gemini API key field in the sidebar.

## Security
Never commit API keys. `.streamlit/secrets.toml` and `.env` are ignored by Git. Do not upload real personal, patient, or confidential data.

## Demo flow
1. Upload 2–3 course PDFs and one previous question paper.
2. Ask a question that is answered in the PDFs.
3. Show the citations and retrieved source sections.
4. Ask something not in the uploaded files and show the not-covered behavior.
5. Generate the five-day revision plan.

## Known limitations
- Scanned PDFs/image-only pages need OCR.
- Retrieval is TF-IDF, a lightweight lexical baseline; it can miss paraphrases.
- Citation locations identify the source section/page/slide, not a verified sentence-level citation.
- This is a prototype; verify study answers against the original material.
