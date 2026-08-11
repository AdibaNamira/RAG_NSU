import os
import streamlit as st
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from langchain.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.document_loaders import TextLoader
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from torch import bfloat16

@st.cache_resource(show_spinner="Loading LLM and embeddings...")
def initialize():
    # Load and split documents
    loader = TextLoader("/content/NSU_Admission.txt", encoding="utf8")
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = splitter.split_documents(documents)

    # Load embeddings and vector store
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L12-v2", model_kwargs={"device": "cuda"})
    vectordb = Chroma.from_documents(documents=splits, embedding=embeddings)
    retriever = vectordb.as_retriever()

    # Load LLaMA-2 model with quantization
    model_id = "meta-llama/Llama-2-7b-chat-hf"
    hf_token = os.environ.get("HF_TOKEN")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=bfloat16
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        token=hf_token,
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)

    # Use text-generation instead of text2text-generation for causal models
    gen_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device_map="auto",
        max_new_tokens=256,
        temperature=0.2,
        do_sample=False,
        return_full_text=False
    )

    llm = HuggingFacePipeline(pipeline=gen_pipeline)

    return retriever, llm

# Init once only
retriever, llm = initialize()

# Shorter prompt template for faster processing
PROMPT_TEMPLATE = """[INST] Context:
{context}

Question: {question} [/INST]
Helpful Answer:
"""
PROMPT = PromptTemplate.from_template(PROMPT_TEMPLATE)

# Build QA Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"verbose": False, "prompt": PROMPT}
)

# --- Streamlit UI ---
st.set_page_config(page_title="NSU Chatbot", layout="centered")
st.title("🔧 NSU Chatbot")
st.write("Ask about North South University.")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
if query := st.chat_input("Ask a question about NSU ..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = qa_chain.run(query)
                # Remove unnecessary prefix if present
                if isinstance(result, str) and "Helpful Answer:" in result:
                    result = result.split("Helpful Answer:", 1)[-1].strip()

                st.markdown(result)
                st.session_state.messages.append({"role": "assistant", "content": result})
            except Exception as e:
                error_msg = f"❌ Error: {e}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})