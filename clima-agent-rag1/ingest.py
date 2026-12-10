from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Load all PDFs inside the data folder
loader = PyPDFDirectoryLoader(
    "data",
    glob="**/*.pdf",
    silent_errors=True,
)
docs = loader.load()
print(f"Loaded {len(docs)} total pages across all PDFs.")

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)
print(f"Split into {len(chunks)} chunks.")

# 3. Use the exact same embedding model and directory as agent.py
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db",
)
print(f"Successfully indexed {len(chunks)} chunks into chroma_db.")