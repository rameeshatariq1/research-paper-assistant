import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
import llm
import json
_ef = None
client = chromadb.PersistentClient(path="data/chroma")

def embed(texts):
    global _ef
    if _ef is None:
        _ef = DefaultEmbeddingFunction()
    return [[float(x) for x in e] for e in _ef(texts)]

def chunk(text, size=900, overlap=150):
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size])
        i += size - overlap
    return out

def index(pid, pages):
    col = client.get_or_create_collection(f"p_{pid}", metadata={"hnsw:space": "cosine"})
    docs, metas, ids = [], [], []
    for pg, text in pages:
        for j, c in enumerate(chunk(text)):
            if len(c.strip()) < 40:
                continue
            docs.append(c)
            metas.append({"page": pg})
            ids.append(f"{pid}-{pg}-{j}")
    for i in range(0, len(docs), 24):
        s = slice(i, i + 24)
        col.add(ids=ids[s], documents=docs[s], metadatas=metas[s], embeddings=embed(docs[s]))
    return len(docs)

def retrieve(pid, q, k=5):
    col = client.get_collection(f"p_{pid}")
    e = embed([q])
    r = col.query(query_embeddings=e, n_results=k)
    return [{"text": d, "page": m["page"]} for d, m in zip(r["documents"][0], r["metadatas"][0])]

LEVELS = {
    "beginner": "Explain very simply, like to a first-year student. Avoid jargon; define any term you use.",
    "student": "Explain clearly for a university student with basic ML knowledge.",
    "expert": "Be technical and precise. Assume the reader is a researcher.",
}
LANGS = {
    "english": "Answer in English.",
    "roman_urdu": "Answer in Roman Urdu (Urdu written in English letters). Keep technical terms in English.",
    "urdu": "Answer in Urdu script. Keep technical terms in English.",
}

def answer(pid, question, level="student", lang="english", history=None):
    ctx = retrieve(pid, question)
    context = "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c in ctx)
    system = (
        "You are a research paper assistant. Answer ONLY from the paper excerpts provided. "
        "If the answer is not in the excerpts, say the paper does not mention it. "
        "Cite pages inline like (p. 4). Use short paragraphs or bullets.\n"
        f"{LEVELS.get(level, LEVELS['student'])}\n{LANGS.get(lang, LANGS['english'])}"
    )
    msgs = [{"role": "system", "content": system}]
    msgs += (history or [])[-6:]
    msgs.append({"role": "user", "content": f"Paper excerpts:\n{context}\n\nQuestion: {question}"})
    reply = llm.chat(msgs)

    seen, sources = set(), []
    for c in ctx:
        if c["page"] not in seen:
            seen.add(c["page"])
            sources.append({"page": c["page"], "snippet": c["text"][:260].replace("\n", " ") + "…"})
    sources.sort(key=lambda s: s["page"])
    return reply, sources


def overview(pid, max_chars=14000):
    col = client.get_collection(f"p_{pid}")
    r = col.get(include=["documents", "metadatas"])
    items = sorted(zip(r["metadatas"], r["documents"]), key=lambda x: x[0]["page"])
    total = sum(len(d) for _, d in items)
    if total > max_chars:
        step = -(-total // max_chars)
        items = items[::step]
    return "\n\n".join(f"[Page {m['page']}]\n{d}" for m, d in items)

TASKS = {
    "summary": (
        'Create a structured summary. Return JSON: {"tldr": "2-3 sentence overview", "sections": ['
        '{"title": "Problem", "content": "...", "pages": [1]}, {"title": "Method", ...}, '
        '{"title": "Dataset", ...}, {"title": "Results", ...}, {"title": "Limitations", ...}, '
        '{"title": "Future Work", ...}]}. "pages" = page numbers the info came from. '
        'If a section is not in the paper, write "Not mentioned in the paper."'
    ),
    "glossary": (
        'Pick the 8 most important technical terms of this paper and explain each. Return JSON: '
        '{"terms": [{"term": "...", "definition": "1-2 simple sentences", "page": 1}]}'
    ),
    "quiz": (
        'Create 5 multiple-choice questions to test understanding of this paper. Return JSON: '
        '{"questions": [{"q": "...", "options": ["A","B","C","D"], "answer": 0, '
        '"explain": "why it is correct", "page": 1}]}. "answer" is the index (0-3) of the correct option.'
    ),
}

def structured(pid, kind, level="student", lang="english"):
    system = (
        "You are a research paper assistant. Use ONLY the paper text provided. "
        "Return valid JSON only. Keep JSON keys in English; only the values follow the language rule.\n"
        f"{LEVELS.get(level, LEVELS['student'])}\n{LANGS.get(lang, LANGS['english'])}"
    )
    user = f"Paper text:\n{overview(pid)}\n\nTask: {TASKS[kind]}"
    out = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                   temperature=0.3, json_mode=True)
    return json.loads(out)

def compare(papers, mode="table", lang="english"):
    blocks = "\n\n=====\n\n".join(
        f"PAPER {i + 1}: {t}\n{overview(pid, 5000)}" for i, (pid, t) in enumerate(papers))
    system = ("You are a research assistant. Use ONLY the paper texts provided. "
              "Keep JSON keys in English.\n" + LANGS.get(lang, LANGS["english"]))
    if mode == "table":
        task = ('Compare the papers. Return JSON: {"papers": [{"title": "short title", "problem": "...", '
                '"method": "...", "dataset": "...", "results": "...", "limitations": "..."}]} '
                'in the same order as given. Max 2 sentences per value. '
                'If missing, write "Not mentioned".')
        out = llm.chat([{"role": "system", "content": system},
                        {"role": "user", "content": f"{blocks}\n\nTask: {task}"}],
                       temperature=0.3, json_mode=True)
        return json.loads(out)
    task = ("Write a literature review in academic related-work style (3-4 paragraphs, markdown). "
            "Group the papers by theme, compare their approaches, refer to them as (Paper 1), (Paper 2), etc. "
            "End with a short '**Research gaps**' list of 2-3 bullet points.")
    out = llm.chat([{"role": "system", "content": system},
                    {"role": "user", "content": f"{blocks}\n\nTask: {task}"}], temperature=0.4)
    return {"review": out}