# Sri Ramakrishna RAG Assistant

A Retrieval-Augmented Generation (RAG) chatbot that answers questions grounded in six texts on Sri Ramakrishna: *The Gospel of Sri Ramakrishna* and all five volumes of *Sri Sri Ramakrishna Kathamrita*. It retrieves actual passages from these books and answers only from that context, reducing hallucination and enabling accurate citations by book and page.

## Features

- Multi-source retrieval across 6 books (~4,700+ chunks), with citations like "Kathamrita, Vol. 3, Page 20"
- Query rewriting for cleaner search phrases, with logic to preserve named entities on biographical questions
- Automatic decomposition of complex, multi-part questions into sub-questions
- Calibrated answers that distinguish "not found," "partial," and direct answers instead of always sounding confident
- Graceful handling of API rate limits with accurate retry messaging

## Tech stack

- **Embeddings:** sentence-transformers/all-MiniLM-L6-v2 (local, no API cost)
- **LLM:** Llama 3.3 70B via Groq API (query rewriting, decomposition, answer generation)
- **Vector store:** ChromaDB
- **Framework:** LangChain
- **UI:** Streamlit

## Setup

```bash
git clone https://github.com/aashish15604/Sri-Ramakrishna-Rag-Assistant.git
cd Sri-Ramakrishna-Rag-Assistant
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Add a `.env` file with `GROQ_API_KEY=your_key_here`, place source PDFs in `data/`, then:

```bash
python -m ingest.vector_store
streamlit run app.py
```

## Notable design decisions

- **Fixed a query-rewrite bug** where stripping named entities from questions caused retrieval to drift toward generic content on biographical questions (e.g. "last words of the master"). Fixed by preserving entities on event-type questions and searching both the rewritten and original query.
- **Answer calibration** distinguishes between no answer found, partial/indirect information, and a direct answer, instead of always forcing confident-sounding responses.
- **Source-aware deduplication** keys on (book, page) instead of page number alone, since page numbers repeat across different books.
