# RAG-WITH-CONTEXT-BASED-MEREDIAN-

Summary of the project

Meridian is a single-file Streamlit app for asking questions about your own documents.

Purpose: it answers only from the PDF, Word, Markdown, text or CSV files you upload, and cites numbered passages.
Retrieval: it combines BM25 keyword search, TF-IDF phrase matching and optional semantic vectors. The rankings are merged with reciprocal rank fusion, and a diversity setting removes near-duplicate passages.
Answers: a Groq-hosted model writes the answer and cites passages as [1], [2]. It says so when the documents don't cover the question, and if nothing matches it doesn't answer at all.
Review: the Evidence panel shows each retrieved passage with the matching words highlighted and marks the ones the answer actually used.
Views: Ask, Library, Inspector (retrieval testing without a key) and Session (statistics, export, and project save and open).
Limits: everything lives in the browser session, and scanned PDFs need OCR before they can be indexed.
