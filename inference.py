import re
from langchain_ollama import ChatOllama 
import json
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


# --- Retrieve chunks, then fetch linked tables/figures via parent_chunk_id ----
def fetch_linked_elements_for_chunk(db, chunk_id):
    # Returns the table/figure Documents whose metadata.parent_chunk_id == chunk_id
    res = db._collection.get(
        where={"parent_chunk_id": chunk_id},
        include=["documents", "metadatas"],
    )

    linked = []
    for txt, md, _id in zip(res["documents"], res["metadatas"], res["ids"]):
        md = md or {}
        linked.append(Document(page_content=txt, metadata=md))

    return linked


def retrieve_chunks_with_linked_elements(db, query, k= 4):
    chunks = db.similarity_search(query, k=k)

    results = []
    for ch in chunks:
        chunk_id = (ch.metadata or {}).get("chunk_id")
        if not chunk_id:
            results.append({"chunk": ch, "elements": []})
            continue

        linked = fetch_linked_elements_for_chunk(db, chunk_id)
        results.append({"chunk": ch, "elements": linked})

    return results

def _format_citation(md: dict) -> str:
    doc = md.get("filename") or "Unknown Document"
    item = md.get("section_title")
    page = md.get("page")
    page_str = f"p. {page}" if page is not None else "p. N/A"

    return f'["{doc}", "{item}", "{page_str}"]'

def build_context_pack(retrieved, max_chars_per_block=2500) -> str:
    """
    Build a context string with source metadata that the LLM must cite.
    """
    blocks = []
    sid = 1

    for r in retrieved:
        ch = r["chunk"]
        md = ch.metadata or {}
        citation = _format_citation(md)

        text = (ch.page_content or "").strip()
        if len(text) > max_chars_per_block:
            text = text[:max_chars_per_block] + "…"

        blocks.append(
            f"[S{sid}] SOURCE: {citation}\n"
            f"TEXT:\n{text}\n"
        )
        sid += 1

        for el in r.get("elements", []):
            emd = el.metadata or {}
            emd["section_title"] = md.get("section_title")

            ecitation = _format_citation(emd)
            etext = (el.page_content or "").strip()
            if len(etext) > max_chars_per_block:
                etext = etext[:max_chars_per_block] + "…"

            blocks.append(
                f"[S{sid}] SOURCE: {ecitation}\n"
                f"TYPE: {emd.get('element_type','child')}\n"
                f"TEXT:\n{etext}\n"
            )
            sid += 1

    return "\n---\n".join(blocks)


def rerank(query: str, docs, max_chars=2500):
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")  # local
    pairs = [(query, (d["chunk"].page_content or "")[:max_chars]) for d in docs]
    scores = reranker.predict(pairs)  # higher = better
    ranked = [d for _, d in sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)]
    return ranked

def answer_query_rag(question, k=3) -> str:
    # load prompt from json file
    with open("rag_qa_system_prompt.json", "r") as f:
        data = json.load(f)
        RAG_QA_SYSTEM_PROMPT = data["prompt"]

    llm = ChatOllama(model="llama3.2-vision", temperature=0)

    embedding_model="nomic-embed-text"
    persist_directory = "db/chroma"

    db = Chroma(
        persist_directory=persist_directory,
        embedding_function=OllamaEmbeddings(model=embedding_model),
        collection_name="rag_pdfs" # Critical fix
    )

    retrieved_candidates = retrieve_chunks_with_linked_elements(db, question, k=k*20)

    retrieved = rerank(question, retrieved_candidates, max_chars=2500)[:k]
    
    media_scored_all = []
    for et_type in ("table", "figure"):
        media_scored_all.extend(
            db.similarity_search_with_score(
                question, k=6, filter={"element_type": et_type}  # pool >3 then prune
            )
        )
    media_scored_all.sort(key=lambda x: x[1])
    top_media_docs = [doc for doc, score in media_scored_all[:3]]

    retrieved_plus = retrieved + [{"chunk": d, "linked": []} for d in top_media_docs]
    context = build_context_pack(retrieved_plus)

    if not context.strip():
        answer_text = "This question cannot be answered based on the provided documents."
        citations = []
        return answer_text, citations

    messages = [
        {"role": "system", "content": RAG_QA_SYSTEM_PROMPT},
        {"role": "user", "content": f"QUESTION:\n{question}\n\nCONTEXT:\n{context}"},
    ]

    resp = llm.invoke(messages)
    ans = resp.content.strip()

    if "This question cannot be answered based on the provided documents." in ans:
            # print("ANSWER: This question cannot be answered based on the provided documents.")
            answer_text = "This question cannot be answered based on the provided documents."
            citations = []
    elif "Not specified in the document." in ans:
        # print("ANSWER: Not specified in the document.")
        answer_text = "Not specified in the document."
        citations = []
    else:
        parts = re.split(r'(\[".*?\])', ans)  # split on citations
        answer_text = parts[0].strip()  # text before first citation
        citations = [p for p in parts[1:] if p.startswith('["')]  # extract citations
    return {"answer": answer_text, "sources": citations}


if __name__ == "__main__":
    # !ollama pull llama3.2-vision
    questions = json.load(open("questions.json"))
    print("=== RAG QA Examples ===")
    answers = []
    for q in questions:
        print(f"\nQUESTION: {q['question_id']}")
        print(f"\nQUESTION: {q['question']}")
        ans = answer_query_rag(q['question'])
        ans['question_id'] = q['question_id']
        print("ANSWER:", ans['answer'])
        print("CITATIONS:")
        for c in ans['sources']:
            print(c)
        answers.append(ans)
    with open("evaluation_answers.json", "w") as f:
        json.dump(answers, f, indent=2)


