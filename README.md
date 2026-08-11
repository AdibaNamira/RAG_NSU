# NSU RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about North South University admissions, built with LangChain, Chroma, and a LLaMA-2 model served through Streamlit.

## Setup

1. Install dependencies (see imports in `app.py` / `NSU_RAG.ipynb`).
2. Get a Hugging Face access token from https://huggingface.co/settings/tokens (Read access is enough).
3. Set it as an environment variable before running the app:

   ```bash
   export HF_TOKEN="your_token_here"       # macOS/Linux
   setx HF_TOKEN "your_token_here"         # Windows (new terminal needed after)
   ```

4. Run the app:

   ```bash
   streamlit run app.py
   ```

## Files

- `app.py` — Streamlit chat interface
- `NSU_RAG.ipynb` — notebook version / experimentation
- `NSU_Admissions.txt` — source data used for retrieval
