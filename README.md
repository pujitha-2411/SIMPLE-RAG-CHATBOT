# RAG Chatbot with LangChain, Gemini, and Streamlit

This project is a simple beginner-friendly Retrieval-Augmented Generation (RAG) chatbot.
It loads a local PDF or text file, splits the content into chunks, creates Gemini embeddings,
stores them in a FAISS vector database, retrieves the most relevant chunks, and sends that
context to Gemini for the final answer.

## Features

- LangChain-based RAG pipeline
- Gemini API for embeddings and chat responses
- PDF and text file support
- FAISS vector store
- Streamlit web UI
- Simple command-line chat interface

## Project Structure

- `app.py` - Streamlit UI
- `chat_cli.py` - terminal chat interface
- `rag_bot/document_loader.py` - document loading
- `rag_bot/text_splitter.py` - chunking
- `rag_bot/embeddings.py` - Gemini embeddings
- `rag_bot/vector_store.py` - FAISS vector store creation
- `rag_bot/retrieval.py` - retriever helper
- `rag_bot/response_generator.py` - Gemini response generation
- `rag_bot/rag_chain.py` - end-to-end chatbot helper

## Setup

1. Create and activate a Python virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your Gemini API key:

   ```env
   GOOGLE_API_KEY=your_real_key_here
   ```

4. Put a local PDF or text file anywhere on your machine.

## Run the Streamlit UI

```bash
streamlit run app.py
```

Then upload your document in the sidebar and click **Build chatbot**.

## Run the CLI Chat

```bash
python chat_cli.py --file path\to\your\document.pdf
```

You can also use a text file:

```bash
python chat_cli.py --file path\to\your\document.txt
```

Type `exit` or `quit` to stop the terminal chat.

## How It Works

1. Load the document from a local file.
2. Split the document into overlapping chunks.
3. Generate embeddings for each chunk using Gemini.
4. Store the embeddings in a FAISS index.
5. Retrieve the top matching chunks for a user question.
6. Send the retrieved context plus the question to Gemini.
7. Return a conversational answer grounded in the document.

## Notes

- The chatbot answers best when the uploaded document contains the information being asked about.
- If the answer is not in the document, Gemini will say it does not know instead of guessing.
