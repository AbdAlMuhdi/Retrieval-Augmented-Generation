import os
import faiss
import numpy as np
import pickle
import requests
import json

from langchain_ollama import OllamaEmbeddings


# 1) LOAD EMBEDDINGS + FAISS INDEX
embedder = OllamaEmbeddings(model="qwen3-embedding:8b")


def load_vectorstore(index_path="faiss_index"):
    index_file = f"{index_path}/index.faiss"
    store_file = f"{index_path}/index.pkl"

    if not os.path.exists(index_file):
        raise FileNotFoundError("❌ index.faiss not found")

    if not os.path.exists(store_file):
        raise FileNotFoundError("❌ index.pkl not found")

    # Load FAISS
    index = faiss.read_index(index_file)

    # Load LangChain docstore + mapping
    with open(store_file, "rb") as f:
        store, index_to_docstore_id = pickle.load(f)

    docstore = store._dict
    docs = []

    for i in range(len(index_to_docstore_id)):
        doc_id = index_to_docstore_id[i]
        doc = docstore[doc_id]
        docs.append(doc.page_content)

    return index, docs


faiss_index, faiss_docs = load_vectorstore()


# 2) Retrieve Context from FAISS
def retrieve_context(question, top_k=1):
    embedding = embedder.embed_query(question)
    embedding_np = np.array([embedding]).astype("float32")

    distances, indices = faiss_index.search(embedding_np, top_k)

    results = []
    for idx in indices[0]:
        results.append(faiss_docs[idx])

    return "\n".join(results)


# 3) STREAMING MODEL CALL USING OLLAMA /api/generate
def ask_model_stream(question, chat_history, context):
    url = "http://localhost:11434/api/generate"

    prompt = f"""انت مساعد ذكي متخصص في المجال الطبي.
    تتحدث باللغة العربية الفصحى.
    استخدم المعلومات الموجودة في الملف للإجابة على الأسئلة الخاصة بالمستشفى.
    لا تذكر تفاصيل عن المصدر أو السياق.
    أجب بإجابات مفصلة وواضحة.
            لا تضع اي علامات ترقيمية في اجاباتك مثل النجوم(*), الشرطات (-) او غيرها.
            اختصر من اجابتك الا اذا طلب منك تفصيل اكثر.
            لا تجب اي سؤال خارج نطاق المجال الطبي والمستشفى.
            الا اذا كان تعريف عن نفسك او عن المستشفى او عن الشخص
            
    اعتمد على السياق التالي إن وُجد:
    {context}

    المحادثة السابقة:
    {chat_history}

    السؤال:
    {question}

    الإجابة:
    """

    data = {
        "model": "qwen3:14b",
        "prompt": prompt,
        "stream": True
    }

    # yield RESPONSE TOKENS
    with requests.post(url, json=data, stream=True) as r:
        for line in r.iter_lines():
            if not line:
                continue

            decoded = json.loads(line.decode("utf-8"))

            if "response" in decoded:
                token = decoded["response"]
                if token.strip():
                    yield token

            if decoded.get("done"):
                break


# 4) PROCESS QUESTION (USED BY FASTAPI)
def process_question(question, chat_history):
    # 1) Get RAG Context
    context = retrieve_context(question)

    # 2) Return a generator with tokens
    return ask_model_stream(question, chat_history, context)
