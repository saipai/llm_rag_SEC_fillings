from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
import os
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title
from langchain_core.documents import Document
from langchain_ollama import ChatOllama


# load all pdf files in a folder
def load_pdfs_from_folder(folder_path: str):
    pdf_files = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(".pdf"):
                pdf_files.append(os.path.join(root, file))
    return pdf_files

# ======================= set up vector db =========================
def get_or_create_chroma_db(
    persist_directory,
    collection_name,
    embedding_model):


    # Ensure the persist directory exists (Chroma writes files here)
    os.makedirs(persist_directory, exist_ok=True)

    # Embedding function (runs locally via Ollama)
    embeddings = OllamaEmbeddings(model=embedding_model)

    # Create/load the collection (same name + same persist directory loads existing DB)
    return Chroma(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )

# ======================= PARITIONING =========================
# partition a pdf file
def partition_a_pdf(pdf_path: str):

    print("--- Partitioning PDF ---")
    elements = partition_pdf(
            filename=pdf_path,
            strategy="fast",
            infer_table_structure=True,
            extract_image_block_types=["Image"],
            extract_image_block_to_payload=True,
        )

    print(len(elements))

    return elements

# Normalize unstructured elements into simple dict records for future use in building image and table embeddings.

# get page number of element
def _page(el):
    md = getattr(el, "metadata", None)
    return None if md is None else (getattr(md, "page_number", None) or getattr(md, "page_num", None))


# build records
def build_element_records(elements, max_table_payload_chars=20000):
    # Normalize Unstructured elements into simple dict records

    records = []

    for i, el in enumerate(elements):
        cls = type(el).__name__          # e.g., "Table", "Image", "NarrativeText"
        md = getattr(el, "metadata", None)

        rec= {
            "element_idx": i,
            "type": cls.lower(),
            "page": _page(el),
            "text": getattr(el, "text", "") or "",
            "table_payload": None,
            "image_b64": None,
            "element_obj": el,
        }

        if cls == "Table":
            html = getattr(md, "text_as_html", None) if md else None
            rec["table_payload"] = (html or rec["text"] or "")[:max_table_payload_chars]

        elif cls == "Image":
            rec["image_b64"] = getattr(md, "image_base64", None) if md else None

        records.append(rec)

    return records


# ======================= CHUNKING =========================
def chunk_elements_by_title(
    elements,
    max_characters: int = 1500,
    new_after_n_chars: int = 1000,
    combine_text_under_n_chars: int = 200):
    print("--- Chunking PDF ---")

    # chunk_by_title looks for Title-like elements to guide splitting
    # so the resulting chunks align to document sections.
    chunks = chunk_by_title(
        elements=elements,                      # (1) feed the ordered element list
        max_characters=max_characters,          # (2) hard chunk size cap
        new_after_n_chars=new_after_n_chars,    # (3) soft cap for splitting
        combine_text_under_n_chars=combine_text_under_n_chars,  # (4) merge tiny blocks
        overlap=500,                            # (5) overlap between chunks
    )

    return chunks

# Helper: robust page number extraction for chunks
def infer_chunk_page(chunk):
    md = getattr(chunk, "metadata", None)
    orig = getattr(md, "orig_elements", None) if md else None

    if orig:
        pages = []
        for el in orig:
            p = _page(el)
            if isinstance(p, int):
                pages.append(p)

    return _page(chunk)


# Helper: stable chunk id
def stable_chunk_id(doc_id, page, chunk_index):
    # if page is unknown, use 'na' so ID generation always succeeds
    page_str = str(page) if page is not None else "na"
    return f"{doc_id}|p{page_str}|c{chunk_index}"


# chunks -> Documents + IDs
def build_narrative_documents(pdf_path, chunks):
    print("--- Building narrative Documents with metadata and stable IDs ---")

    filename = os.path.basename(pdf_path)  # used for user-friendly citations
    doc_id = os.path.splitext(filename)[0]  # simple doc_id from filename

    docs = []
    ids = []

    # chunk_index is 1-based so it reads nicer in citations and debugging
    for chunk_index, chunk in enumerate(chunks, start=1):

        # 1) Get the chunk text as-is (no whitespace cleaning)
        text = getattr(chunk, "text", "") or ""

        # 2) Infer page number for citations (best effort)
        page = infer_chunk_page(chunk)

        # 3) Build stable IDs (used as Chroma IDs for upsert/dedupe)
        chunk_id = stable_chunk_id(doc_id, page, chunk_index)

        # 4) Get section title
        section_title = " "
        for el in getattr(chunk.metadata, "orig_elements", []) or []:
            if el.to_dict()['type'] == "Title" and "Item" in el.to_dict()['text']:
                # get only the Item part of the title, e.g., "Item 1A"
                section_title = el.to_dict()['text'].strip().split("Item")[-1].strip() if "Item" in el.to_dict()['text'] else el.to_dict()['text'].strip()
                break

        # 5) Build the LangChain Document
        #    page_content: embedded
        #    metadata: for citations + filtering + tracing
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": pdf_path,          # full file path (provenance)
                    "filename": filename,        # file name only (nice for citations)
                    "doc_id": doc_id,            # stable document id
                    "page": page,                # page number (best effort)
                    "section_title": section_title, # section title (if found)
                    "element_type": "narrative", # distinguish from table/figure docs
                    "chunk_index": chunk_index,  # 1..N
                    "chunk_id": chunk_id,        # stable chunk identifier
                },
            )
        )

        # 5) Store IDs in parallel list so db.add_documents(docs, ids=ids) works
        ids.append(chunk_id)

    return docs, ids


def add_documents_to_chroma(
    db,
    docs,
    ids,
    batch_size: int = 64):
    if len(docs) != len(ids):
        raise ValueError(f"docs and ids length mismatch: {len(docs)} vs {len(ids)}")

    for i in range(0, len(docs), batch_size):
        db.add_documents(docs[i : i + batch_size], ids=ids[i : i + batch_size])

# Create AI-enhanced summary for figure or table elements to improve RAG retrieval
def create_ai_enhanced_summary(obj, llm_table, llm_image) -> str:
    
    # Build the text prompt
    prompt_text = f"""You are creating a searchable description for document content retrieval.
    YOUR TASK:
    Generate a comprehensive, searchable description that covers:

    1. Key facts, numbers, and data points from text and tables. Be mindful of numbers related to financials and company performance
    2. Main topics and concepts discussed  
    3. Questions this content could answer
    4. Visual content analysis (charts, diagrams, patterns in images)
    5. Alternative search terms users might use
    6. Should be suitable for retrieval in a RAG system
    7. Keep in mind units in tables (e.g., millions, percentages) and their significance

    Make it detailed and searchable - prioritize findability over brevity.
    """
    if obj['image_b64']:
        prompt_text += "The content includes an image, so please analyze the visual content carefully and include insights in the summary."
        messages = [
            {"role": "system", "content": prompt_text},
            {"role": "user", "content": [
                {
                    "type": "text", 
                    "text": f"""
                    <preceding_text>{obj['before_context']}</preceding_text>
                    <caption>{obj['caption']}</caption>
                    """
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{obj['image_b64']}"
                    }
                },
                {
                    "type": "text", 
                    "text": f"""
                    <following_text>{obj['after_context']}</following_text>
                    
                    Please summarize the image above using the context tags provided.
                    """
                }
            ]}
        ]
        response = llm_image.invoke(messages)

    elif obj['table_payload']:
        prompt_text += "The content includes a table, so please analyze the table carefully and include key data points and insights in the summary."
        messages = [
            {"role": "system", "content": prompt_text},
            {"role": "user", "content": [
                {
                    "type": "text", 
                    "text": f"""
                    <preceding_text>{obj['before_context']}</preceding_text>
                    <caption>{obj['caption']}</caption>
                    <table>{obj['table_payload']}</table>
                    <following_text>{obj['after_context']}</following_text>
                    
                    Please summarize the table above using the context tags provided.
                    """
                }
            ]}
        ]
    # Send to AI and get response
        response = llm_table.invoke(messages)
    
    return response.content

def build_element_to_chunk_map(chunks):
    """
    Build a map: id(element_obj) -> chunk_index (1-based)
    This relies on chunk.metadata.orig_elements being present.
    """
    mapping = {}                          # Initialize empty map.
    for chunk_index, ch in enumerate(chunks, start=1):      # Use 1-based indices for chunk citations.
        md = getattr(ch, "metadata", None)                # Read chunk metadata.
        orig = getattr(md, "orig_elements", None) if md else None  # Extract orig_elements list if present.
        if not orig:                                      # If missing, skip (no parent linking possible here).
            continue
        for el in orig:                                   # Each el is an original Unstructured element object.
            mapping[id(el)] = chunk_index                   # Key on id(el) so we can match record["element_obj"].
    return mapping

def surrounding_text_and_caption(
    records,
    idx,
    before_chars = 1200,
    after_chars = 1200):

    def is_textish(r) :
        t = r.get("type")                                # Read normalized type label.
        return bool(r.get("text")) and (t not in ("table", "image"))  # Keep only narrative-ish text.
    
    # ---- context before ----
    before_parts = []                          # Accumulate pieces in reverse then flip.
    n = 0                                                 # Track chars accumulated.
    for j in range(idx - 1, -1, -1):                      # Walk backwards from the element.
        if is_textish(records[j]):                        # Only include text-like records.
            txt = records[j]["text"]                      # Use raw text as-is.
            if n + len(txt) > before_chars:               # Stop if adding exceeds budget.
                break
            before_parts.append(txt)                      # Add the text block.
            n += len(txt)                                 # Update budget usage.
    context_before = "\n".join(reversed(before_parts))         # Restore original order.

    # ---- context after ----
    after_parts = []                           # Accumulate pieces in forward order.
    n = 0                                                 # Reset budget.
    for j in range(idx + 1, len(records)):                # Walk forward from the element.
        if is_textish(records[j]):                        # Only include text-like records.
            txt = records[j]["text"]                      # Use raw text as-is.
            if n + len(txt) > after_chars:                # Stop if adding exceeds budget.
                break
            after_parts.append(txt)                       # Add the text block.
            n += len(txt)                                 # Update budget usage.
    context_after = "\n".join(after_parts)                    # Already in forward order.

    caption = ""                         # Accumulate pieces in reverse then flip.
    for j in range(idx - 1, -1, -1):                      # Walk backwards from the element.
        if records[j].get("type") in ("title", "figurecaption"):  # Only include specific types like title or figurecaption.
            caption = records[j]["text"]                      # Use raw text as-is.
            break

    return context_before, context_after, caption                         # Return both contexts and caption.

def stable_element_id(doc_id, page, element_type, element_index):
    # Element IDs are unique per PDF using doc_id + page + type + element_idx.
    page_str = str(page) if page is not None else "na"
    return f"{doc_id}|p{page_str}|{element_type}|e{element_index}"

def build_child_documents(
    pdf_path: str,
    doc_id: str,
    records,
    chunks,
    llm_table,
    llm_image,
    before_chars: int = 1200,
    after_chars: int = 1200):
    # create Documents for tables and figures with AI-enhanced summaries and rich metadata linking back to parent narrative chunks

    filename = os.path.basename(pdf_path)  # used for user-friendly citations
    el_to_chunk = build_element_to_chunk_map(chunks)        # Map id(element_obj) -> chunk_index for parent linking.

    child_docs = []                         # Output docs container.
    child_ids = []                               # Output ids container.

    for r in records:                                       # Iterate over normalized element records.
        # print(f"Processing record number {records.index(r)} out of {len(records)}")  
        if r.get("type") not in ("table", "image"):         # Only handle tables and images for child docs.
            continue

        idx = int(r["element_idx"])                         # Stable element index within this PDF.
        page = r.get("page")                                # Page number (may be None).

        before_context, after_context, caption = surrounding_text_and_caption(           # Compute surrounding narrative context.
            records=records,
            idx=idx,
            before_chars=before_chars,
            after_chars=after_chars,
        )

        parent_chunk_index = el_to_chunk.get(id(r["element_obj"]))  # Find which narrative chunk contains this element.
        parent_chunk_id = stable_chunk_id(doc_id, page, parent_chunk_index)  # Build stable parent chunk id.

        if r["type"] == "table":                            # Table branch.
            table_payload = r.get("table_payload") or ""    # Table payload (HTML/text) from Step 3B.
            obj = {
                "before_context": before_context,
                "after_context": after_context,
                "table_payload": table_payload,
                "image_b64": None,
                "caption": caption,
            }
            desc = create_ai_enhanced_summary(obj, llm_table, llm_image)

            page_content = (                                # The text that will be embedded into the vector DB.
                "TABLE DESCRIPTION:\n" + desc + "\n\n"       # Description first to maximize retrieval signal.
                + "RAW TEXT:\n" + (table_payload or "N/A") + "\n\n" # raw HTM included.
                + "CAPTION:\n" + (caption or "N/A") + "\n\n" # Caption included.
                + "CONTEXT BEFORE:\n" + before_context + "\n\n"  # Context helps retrieval for surrounding narrative.
                + "CONTEXT AFTER:\n" + after_context
            )

            md = {                                          # Metadata used for citations + filtering.
                "source": pdf_path,                         # Full file path provenance.
                "filename": filename,                       # Friendly file name.
                "doc_id": doc_id,                           # Stable id for this PDF.
                "page": page,                               # Page number for citation.
                "element_type": "table",                    # Used to filter tables vs figures vs narrative.
                "element_index": idx,                       # Element index for precise source tracking.
                "caption": caption,                         # Caption string if found.
                "parent_chunk_index": parent_chunk_index,   # Back-link to narrative chunk index.
                "parent_chunk_id": parent_chunk_id,         # Back-link to narrative chunk id.
            }

            child_docs.append(Document(page_content=page_content, metadata=md))        # Create LangChain Document.
            child_ids.append(stable_element_id(doc_id, page, "table", idx))            # Create stable element ID.

        else:                                              # Figure/image branch (we store as element_type="figure").
            image_b64 = r.get("image_b64")                  # Base64 payload extracted by Unstructured.
            if image_b64:
                obj = {
                    "before_context": before_context,
                    "after_context": after_context,
                    "table_payload": None,
                    "image_b64": image_b64,
                    "caption": caption,
                }
                desc = create_ai_enhanced_summary(obj, llm_table, llm_image)
            else:
                desc = "Figure present but no image payload extracted."

            page_content = (
                "FIGURE DESCRIPTION:\n" + desc + "\n\n"
                + "CAPTION:\n" + (caption or "N/A") + "\n\n"
                + "CONTEXT BEFORE:\n" + before_context + "\n\n"
                + "CONTEXT AFTER:\n" + after_context
            )

            md = {
                "source": pdf_path,
                "filename": filename,
                "doc_id": doc_id,
                "page": page,
                "element_type": "figure",
                "element_index": idx,
                "caption": caption,
                "parent_chunk_index": parent_chunk_index,
                "parent_chunk_id": parent_chunk_id,
                "image_payload_present": bool(image_b64),
            }

            child_docs.append(Document(page_content=page_content, metadata=md))
            child_ids.append(stable_element_id(doc_id, page, "figure", idx))

    return child_docs, child_ids                             # Return docs + ids ready for db.add_documents(...)

def add_child_docs_to_chroma(db, child_docs, child_ids, batch_size: int = 64):

    # add the child docs to same chroma db as the main docs with necessary mapping for parent-child relationships
    if len(child_docs) != len(child_ids):
        raise ValueError(f"docs/ids mismatch: {len(child_docs)} vs {len(child_ids)}")

    for i in range(0, len(child_docs), batch_size):
        db.add_documents(child_docs[i:i+batch_size], ids=child_ids[i:i+batch_size])


# ======================= MAIN PIPELINE FUNCTION =========================
def add_pdf_to_db(pdf_path, llm_table, llm_image, persist_directory="db/chroma", collection_name="rag_pdfs", embedding_model="nomic-embed-text"):

    # create or load Chroma DB
    db = get_or_create_chroma_db(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_model=embedding_model ,
    )
    
    filename = os.path.basename(pdf_path)  # used for user-friendly citations
    doc_id = os.path.splitext(filename)[0]  # simple doc_id from filename

    elements = partition_a_pdf(pdf_path)
    records = build_element_records(elements)
    chunks = chunk_elements_by_title(elements)

    narrative_docs, narrative_ids = build_narrative_documents(pdf_path, chunks)
    add_documents_to_chroma(db, narrative_docs, narrative_ids)

    print(f"{filename}: {db._collection.count()} documents")

    child_docs, child_ids = build_child_documents(
        pdf_path=pdf_path,
        doc_id=doc_id,
        records=records,
        chunks=chunks,
        llm_table=llm_table,
        llm_image=llm_image,
    )
    add_child_docs_to_chroma(db, child_docs, child_ids)

    print(f"{filename}: {db._collection.count()} documents")


if __name__ == "__main__":
    # # get all pdfs in folder
    pdfs = load_pdfs_from_folder("docs")
    print(pdfs)

    for pdf_path in pdfs:
        llm_table = ChatOllama(model="llama3.2:3b", temperature=0)

        llm_image = ChatOllama(model="llama3.2-vision", temperature=0)

        add_pdf_to_db(pdf_path, llm_table, llm_image, persist_directory="db/chroma", collection_name="rag_pdfs", embedding_model="nomic-embed-text")

