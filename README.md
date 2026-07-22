# YouTube RAG Chatbot

A Retrieval-Augmented Generation (RAG) pipeline that lets you ask natural-language questions about the content of a YouTube video and get answers grounded in its transcript — no more scrubbing through long videos to find the part you need.

## Overview

This project ingests a YouTube video's transcript, breaks it into chunks, embeds those chunks into a vector space, and uses semantic search to retrieve the most relevant pieces of context for a given question. That context is then passed to an LLM (Gemini) which generates a grounded, accurate answer — instead of hallucinating from general knowledge.

## How It Works

```
YouTube Video
     │
     ▼
Transcript Extraction (youtube-transcript-api)
     │
     ▼
Text Chunking (RecursiveCharacterTextSplitter)
     │
     ▼
Embedding Generation (Gemini Embeddings)
     │
     ▼
Vector Store (FAISS)
     │
     ▼
Retriever  ──────┐
                  ▼
Question ──▶ RunnableParallel ──▶ Prompt Template ──▶ Gemini LLM ──▶ Answer
```

## Pipeline Steps

1. **Transcript Extraction** — Pulls the transcript for a given YouTube video ID using `youtube-transcript-api`.
2. **Chunking** — Splits the transcript into overlapping chunks (`chunk_size=1000`, `chunk_overlap=200`) using LangChain's `RecursiveCharacterTextSplitter`, preserving context across chunk boundaries.
3. **Embedding** — Converts each chunk into a dense vector using Google's `gemini-embedding-001` model.
4. **Vector Storage & Retrieval** — Stores embeddings in a **FAISS** index for fast similarity search, and exposes it as a LangChain retriever.
5. **Chain Construction** — Uses LangChain Expression Language (LCEL) with `RunnableParallel` to simultaneously:
   - Retrieve relevant context for the question and format it into plain text
   - Pass the original question through unchanged
6. **Generation** — Feeds the combined context + question into a prompt template, which is passed to **Gemini 3.5 Flash** to generate the final answer, and cleaned up with `StrOutputParser`.

## Tech Stack

| Component | Tool |
|---|---|
| Language | Python |
| Orchestration | LangChain (LCEL) |
| Transcript Source | `youtube-transcript-api` |
| Embeddings | Gemini Embeddings (`gemini-embedding-001`) |
| Vector Store | FAISS |
| LLM | Gemini 3.5 Flash |
| Environment | Google Colab |

## Example

```python
main_chain.invoke("Can you summarize the video?")
```
Returns a natural-language answer synthesized only from the video's actual transcript content — not general model knowledge.

## Design Notes

- **Chunk size of 1000 / overlap of 200** was chosen to balance retrieval precision (smaller chunks = more targeted matches) against context continuity (overlap prevents losing meaning at chunk boundaries).
- **FAISS** was used over managed vector DBs for simplicity and zero infra cost, since transcripts for single videos are small enough to fit comfortably in memory.
- Retrieval and generation are decoupled via `RunnableParallel`, making it straightforward to later swap in a different retriever, add more tools, or extend this into a multi-tool agent.

## Known Limitations / Roadmap

- Currently runs in a notebook (Colab); not yet deployed to a public UI.
- Single-tool retrieval only — no agentic routing (e.g. deciding between video context vs. external web search) yet.
- No formal evaluation set for answer quality.

**Planned improvements:**
- Wrap in a Gradio/Streamlit UI and deploy to Hugging Face Spaces
- Extend into a multi-tool LangChain agent (RAG retriever + web search)
- Add a small evaluation set to measure retrieval/answer quality

## Setup

```bash
pip install youtube-transcript-api langchain-community faiss-cpu tiktoken python-dotenv
pip install -qU langchain-google-genai
```

Set your Gemini API key as an environment variable or Colab secret, then run the notebook cells in order: transcript extraction → chunking → embedding → FAISS index → chain construction → query.****
