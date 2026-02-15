# Read SEC fillings with an LLM-RAG

## 1) Build database

**Goal:** convert a PDF into a *retrieval-friendly* vector database elemets that contains (a) narrative “main” chunks and (b) table/figure “child” elements linked back to the narrative chunk that contains them.

```text
PDF 
  |
  v
partition_pdf
  |
  v
elements
  |
  +--> build_element_records
  |       - normalizes to records with type, page, text, table_payload (HTML), image_b64 information
  |
  +--> chunk_elements_by_title
          - title-aware chunking
          - preserves metadata on type of elements, page number, section number etc.
                |
                v
        build_narrative_documents
          - stores each chunk as a LangChain Document with a stable unique ID
                |
                v
        build_child_documents
          - for each record where type ∈ {table,image}:
              • capture surrounding narrative context (before/after) + best-effort caption
              • map element → parent chunk via id(element_obj) ∈ chunk.metadata.orig_elements
              • include metadata with mapping to parent chunk, unique stand ID etc.
                |
                v
        add_*_to_chroma(db, docs, ids)   (persistent Chroma collection)
```

**Why the main/child split matters:** narrative chunks retrieve *explanations*, while child docs are optimized to retrieve **numbers and visuals** (tables/figures) with their local context and explicit linkage (`parent_chunk_id`) for grounded citation.

---

## 2) RAG pipeline with reranking + media retrieval 

**Goal:** answer user questions using *only* stored context.

```text
User question
  |
  v
A) Candidate retrieval (dense)
   - main chunks with a similarity search
   - linked media if the main chunk has any child docs to be fetched

B) Reranking (precision)
   - query + context is evaluated with a cross-encoder
   - keep top 5 narrative chunks

C) Direct media retrieval
   - query tables/figures directly:
       db.similarity_search_with_score(filter={"element_type": "table"/"figure"})
   - take top 3 media docs and append to context pack 

D) Context packing + QA
   - build a context pack with information from all retrieved chunks and their metadata:
   - pass CONTEXT + QUESTION to the QA LLM with strict “no outside knowledge” rules
```

**Justification for reranking:** While the initial vector search is fast is dense (*kx5*) and **ANN**-based, we use a **cross-encoder reranker** reads `(question, chunk)` jointly to improve **top‑*k* precision**.

---

## 3) Model choices across steps

- **Table description:** `llama3.2:3b` via `ChatOllama`  
  Used to turn raw table HTML into a **searchable description** that includes key numbers, units, likely questions answered, and alternative terms

- **Figure description:** `llama3.2-vision` via `ChatOllama`  
  Used to turn image_base64 into a **searchable description** that includes key numbers, units, likely questions answered, and alternative terms

- **Embeddings:** `nomic-embed-text` via `OllamaEmbeddings`  
  Lightweight local embedding model for chunk/text retrieval on-device. Used uniformly for narrative and child docs.

- **Reranking:** `cross-encoder/ms-marco-MiniLM-L6-v2` (SentenceTransformers CrossEncoder)  
  Small, fast cross-encoder for relevance ordering.

- **QA response:** `with a Llama-family chat model`

  Paired with a strict system prompt that enforces: *answer only from CONTEXT*, handle “not specified”, and emit citations in a fixed format.

---

## 4) Future improvements

- Add an **agent workflow**: (1) auto-generate a document overview + section map at ingest; (2) route queries to the most likely sections before retrieval.
- Make ingestion more scalable: new doc handling with high level document info extraction.
- Correct and improve media retreival for numbers. Observed simple chunking of the PDF improves table context retrieval, so a hybrid db with multiple parsing strategies could be helpful
