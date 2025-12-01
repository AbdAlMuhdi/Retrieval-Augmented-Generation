# Arabic AI Assistant with Text & Image Understanding (RAG + FAISS)

This project is a multi-modal **Arabic AI Assistant** that supports **text** and **image** understanding using a custom **Retrieval-Augmented Generation (RAG)** pipeline. It retrieves accurate answers from a FAISS vector database and uses a vision model to analyze images. Designed for medical and general knowledge use cases.

---

## 🚀 Features
- **Arabic Text Understanding**  
  Interprets user queries and provides context-aware answers.

- **Image Question Answering**  
  Processes images through a vision model to extract and understand visual content.

- **RAG Pipeline**  
  Retrieves relevant information from a FAISS vector store built from Arabic knowledge files.

- **Modular Architecture**  
  Easy to extend for chatbots, medical assistants, document search, or automation tools.

---

## 🧠 Tech Stack
- Python  
- FAISS Vector Search  
- Embeddings / Sentence Transformers  
- LLM (text model)  
- Vision Model (image analysis)  
- Custom RAG Pipeline  

---

## 📂 Project Structure
build_vectorstore.py # Builds FAISS index
model_text.py # Text model pipeline
model_image.py # Vision model pipeline
email_agent.py # Email automation agent (optional)
main.py # Main controller
faiss_index/ # Stored vector database
index.html/ # Assets
المستشفى التخصصي.txt # Sample knowledge base
