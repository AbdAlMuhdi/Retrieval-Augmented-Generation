from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

loader = TextLoader("المستشفى التخصصي.txt", encoding="utf-8")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
docs_split = splitter.split_documents(docs)

embeddings = OllamaEmbeddings(model="qwen3-embedding:8b")

vectorstore = FAISS.from_documents(docs_split, embeddings)

vectorstore.save_local("faiss_index")

vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)


