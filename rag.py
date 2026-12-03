import os, re, json, time, math, sqlite3
from collections import Counter
import llm, pdf_utils

DB = "data/app.db"
os.makedirs("data", exist_ok=True)
NOT_FOUND_COVER = float(os.getenv("NOT_FOUND_COVER", "0.5"))

def _db():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c

with _db() as _c:
    _c.execute("CREATE TABLE IF NOT EXISTS chunks(pid TEXT, page INTEGER, idx INTEGER, text TEXT)")
    _c.execute("CREATE INDEX IF NOT EXISTS ix_chunks_pid ON chunks(pid)")

_cache = {}

# ---------------- storage ----------------
def chunk(text, size=900, overlap=150):
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size])
        i += size - overlap
    return out

def index(pid, pages):
    rows = []
    for pg, text in pages:
        for j, c in enumerate(chunk(text)):
            if len(c.strip()) < 40:
                continue
            rows.append((pid, pg, j, c))
    with _db() as c:
        c.execute("DELETE FROM chunks WHERE pid=?", (pid,))
        c.executemany("INSERT INTO chunks(pid,page,idx,text) VALUES(?,?,?,?)", rows)
    _cache.pop(pid, None)
    return len(rows)

def get_chunks(pid):
    def load():
        with _db() as c:
            return [(r["page"], r["text"]) for r in
                    c.execute("SELECT page,text FROM chunks WHERE pid=? ORDER BY page, idx", (pid,))]
    rows = load()
    if not rows:   # old paper (indexed before lite mode): rebuild from the saved PDF
        path = os.path.join("data/uploads", f"{pid}.pdf")
        if os.path.exists(path):
            _, pages = pdf_utils.extract(path)
            index(pid, pages)
            rows = load()
    return rows

def delete(pid):
    with _db() as c:
        c.execute("DELETE FROM chunks WHERE pid=?", (pid,))
    _cache.pop(pid, None)

# ---------------- text processing ----------------
WORD = re.compile(r"[a-z0-9]+")

EN_STOP = set("""a an the of in on at to for from by with and or but is are was were be been being do does did
this that these those it its as what which who whom how why when where can could should would will shall may
might about into than then there their they them we our you your i me my he she his her not no yes also so such
via use used uses using paper papers article study tell give explain describe list please""".split())
RU_STOP = set("""ka ki ke ko se mein me par pe aur ya yeh ye woh wo is iss us uss kya kyun kyu ku kaise kaisa kaun kon
kis kab kahan hai hain ho hota hoti hote tha thi nahi nahin bhi hi to toh liye lie batao bataiye bata dein do karo
kar kia kiya mujhe mujhy hamein samjhao samjhaye""".split())
RU_DETECT = set("kya hai hain ka ki ke mein kaise kyun batao aur yeh woh nahi mujhe samjhao bataiye kaun kis liye".split())
STOP = EN_STOP | RU_STOP

def stem(w):
    for suf in ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ied", "ness", "ly", "es", "ed", "s"):
        if suf == "s" and w.endswith("ss"):
            continue
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:len(w) - len(suf)]
    return w

def toks(text):
    return [stem(w) for w in WORD.findall(text.lower()) if w not in STOP and len(w) > 1]

SYN_RAW = {
    "limitation": ["drawback", "weakness", "shortcoming", "challenge", "constraint", "future"],
    "problem": ["introduction", "motivation", "objective", "aim", "abstract", "challenge", "propose"],
    "result": ["accuracy", "performance", "evaluation", "experiment", "score", "outperform", "improvement"],
    "method": ["methodology", "approach", "model", "architecture", "proposed", "algorithm", "technique", "framework"],
    "dataset": ["data", "corpus", "benchmark", "samples", "training", "collected"],
    "conclusion": ["summary", "contribution", "concluded", "future"],
    "contribution": ["novel", "propose", "introduce", "present"],
    "future": ["work", "improve", "extend", "limitation"],
    "summary": ["abstract", "conclusion", "overview"],
    "main": ["abstract", "contribution", "propose"],
    "metric": ["accuracy", "precision", "recall", "score", "evaluation"],
    "compare": ["baseline", "versus", "outperform", "comparison"],
    "solve": ["problem", "propose", "address", "objective"],
}
SYN = {stem(k): [stem(x) for x in v] for k, v in SYN_RAW.items()}

def _non_english(q):
    if any(ord(ch) > 127 for ch in q):
        return True
    return any(w in RU_DETECT for w in WORD.findall(q.lower()))

def _to_english(q):
    if not _non_english(q):
        return q
    try:
        out = llm.chat([
            {"role": "system", "content": "Translate the user's question into one short English search query "
             "about a research paper. Output only the English query."},
            {"role": "user", "content": q}], temperature=0)
        return out.strip()[:300] or q
    except Exception:
        return q

# ---------------- BM25 retrieval ----------------
def _bm25(dtoks, qtoks, k1=1.5, b=0.75):
    n = len(dtoks)
    avgdl = (sum(len(d) for d in dtoks) / n) or 1
    df = Counter()
    for d in dtoks:
        for t in set(d):
            df[t] += 1
    scores = []
    for d in dtoks:
        tf, dl, s = Counter(d), len(d), 0.0
        for t in qtoks:
            f = tf.get(t)
            if not f:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
        scores.append(s)
    return scores

def _index_for(pid):
    if pid not in _cache:
        rows = get_chunks(pid)
        if not rows:
            return [], []
        _cache[pid] = (rows, [toks(t) for _, t in rows])
    return _cache[pid]

def _expand(q):
    base = toks(q)
    extra, groups = [], []
    for t in dict.fromkeys(base):
        syn = SYN.get(t, [])
        extra += syn
        groups.append({t, *syn})
    return base, extra, groups

def retrieve(pid, q, k=5):
    """returns (chunks, coverage). coverage = share of the question's keywords found in the top chunks."""
    rows, dtoks = _index_for(pid)
    if not rows:
        return [], 0.0
    base, extra, groups = _expand(q)
    if not groups:   # question had no content words: fall back to the opening of the paper
        return [{"text": t, "page": p, "score": 0.5} for p, t in rows[:k]], 1.0
    scores = _bm25(dtoks, base * 2 + extra)
    order = [i for i in sorted(range(len(rows)), key=lambda i: scores[i], reverse=True)[:k] if scores[i] > 0]
    if not order:
        return [], 0.0
    vocab = set()
    for i in order:
        vocab |= set(dtoks[i])
    cover = sum(1 for g in groups if g & vocab) / len(groups)
    ctx = []
    for i in order:
        ts = set(dtoks[i])
        ctx.append({"text": rows[i][1], "page": rows[i][0],
                    "score": round(sum(1 for g in groups if g & ts) / len(groups), 2)})
    return ctx, cover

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
NOT_FOUND = {
    "english": "I could not find this in the paper. The passages I searched do not cover it, so I won't guess. Try rephrasing, or ask about another section.",
    "roman_urdu": "Yeh baat mujhe paper mein nahi mili, is liye main andaza nahi lagaunga. Sawal thora badal kar ya kisi aur section ke baare mein poochho.",
    "urdu": "یہ بات مجھے پیپر میں نہیں ملی، اس لیے میں اندازہ نہیں لگاؤں گا۔ سوال دوبارہ لکھیں یا کسی اور حصے کے بارے میں پوچھیں۔",
}

# ---------------- chat ----------------
def prepare(pid, question, level="student", lang="english", history=None):
    query = question
    if history and len(question.split()) < 8:          # short follow-up: add previous question for context
        prev = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
        query = f"{prev} {question}"
    ctx, cover = retrieve(pid, _to_english(query))
    if not ctx or cover < NOT_FOUND_COVER:             # NOT-FOUND GUARD
        return None, ctx, cover
    context = "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c in ctx)
    system = (
        "You are a research paper assistant. Answer ONLY from the paper excerpts provided. "
        "If the excerpts only partly cover the question, answer that part and say what is missing. "
        "If the answer is not in the excerpts, say the paper does not mention it. "
        "Cite pages inline like (p. 4). Use short paragraphs or bullets.\n"
        f"{LEVELS.get(level, LEVELS['student'])}\n{LANGS.get(lang, LANGS['english'])}"
    )
    msgs = [{"role": "system", "content": system}]
    msgs += (history or [])[-6:]
    msgs.append({"role": "user", "content": f"Paper excerpts:\n{context}\n\nQuestion: {question}"})
    return msgs, ctx, cover

def sources(ctx):
    seen, out = set(), []
    for c in ctx:
        if c["page"] in seen:
            continue
        seen.add(c["page"])
        out.append({"page": c["page"], "score": c["score"],
                    "snippet": c["text"][:260].replace("\n", " ") + "…"})
    return out

def answer(pid, question, level="student", lang="english", history=None):
    msgs, ctx, _ = prepare(pid, question, level, lang, history)
    if msgs is None:
        return NOT_FOUND.get(lang, NOT_FOUND["english"]), []
    return llm.chat(msgs), sources(ctx)

def answer_stream(pid, question, level="student", lang="english", history=None):
    msgs, ctx, _ = prepare(pid, question, level, lang, history)
    if msgs is None:
        yield {"type": "notfound", "text": NOT_FOUND.get(lang, NOT_FOUND["english"])}
        return
    yield {"type": "sources", "sources": sources(ctx)}
    for t in llm.stream(msgs):
        yield {"type": "token", "text": t}

def followups(question, reply, lang="english"):
    system = ("Suggest 3 short follow-up questions a reader might ask next about this research paper. "
              'Return JSON only: {"questions": ["...", "...", "..."]}. Max 12 words each.\n'
              + LANGS.get(lang, LANGS["english"]))
    out = llm.chat([{"role": "system", "content": system},
                    {"role": "user", "content": f"Question: {question}\n\nAnswer: {reply[:1500]}"}],
                   temperature=0.5, json_mode=True)
    qs = json.loads(out).get("questions", [])
    return [str(x)[:110] for x in qs][:3]

# ---------------- summary / glossary / quiz ----------------
def overview(pid, max_chars=14000):
    items = get_chunks(pid)
    total = sum(len(d) for _, d in items)
    if total > max_chars:
        step = -(-total // max_chars)
        items = items[::step]
    return "\n\n".join(f"[Page {p}]\n{d}" for p, d in items)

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

# ---------------- compare / literature review ----------------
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

# ---------------- evaluation ----------------
def eval_questions(pid, n=8):
    items = get_chunks(pid)
    if not items:
        return []
    maxp = items[-1][0]
    good = []
    for pg, d in items:
        digits = sum(ch.isdigit() for ch in d) / max(len(d), 1)
        if (len(d) >= 500 and digits < 0.12 and pg <= max(2, int(maxp * 0.85))
                and "references" not in d[:150].lower()):
            good.append((pg, d))
    if not good:
        good = items
    step = max(1, len(good) // n)
    picked = good[::step][:n]
    listing = "\n\n".join(f"[{i}]\n{d[:700]}" for i, (_, d) in enumerate(picked))
    out = llm.chat([
        {"role": "system", "content": "You write evaluation questions for a research-paper QA system."},
        {"role": "user", "content": (
            f"{listing}\n\nFor EACH numbered passage write ONE specific question that can be answered "
            "using only that passage. Do not say 'the passage' or 'the text'; write it like a student "
            "asking about the paper. Return JSON: "
            '{"items": [{"i": 0, "question": "..."}]}')}],
        temperature=0.4, json_mode=True)
    res = []
    for it in json.loads(out).get("items", []):
        try:
            i = int(it["i"])
        except (KeyError, ValueError, TypeError):
            continue
        if 0 <= i < len(picked) and it.get("question"):
            res.append({"question": str(it["question"]), "page": picked[i][0]})
    return res

def _judge(question, reply, ctx):
    context = "\n\n".join(c["text"] for c in ctx)
    out = llm.chat([
        {"role": "system", "content": "You are a strict evaluator of RAG answers."},
        {"role": "user", "content": (
            f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER: {reply}\n\n"
            "Break the ANSWER into factual claims. Count how many are directly supported by the CONTEXT. "
            "Rate how well the ANSWER addresses the QUESTION from 1 (not at all) to 5 (fully). "
            'Return JSON only: {"total": 0, "supported": 0, "relevance": 3}')}],
        temperature=0, json_mode=True)
    d = json.loads(out)
    total = max(int(d.get("total", 0)), 0)
    sup = min(max(int(d.get("supported", 0)), 0), total)
    rel = min(max(int(d.get("relevance", 3)), 1), 5)
    return (round(sup / total, 2) if total else None), round(rel / 5, 2)

def eval_one(pid, question, page, level="student", lang="english"):
    t0 = time.time()
    msgs, ctx, cover = prepare(pid, question, level, lang, None)
    pages = [c["page"] for c in ctx]
    rank = next((i + 1 for i, p in enumerate(pages) if p == page), 0)
    row = {"question": question, "page": page, "retrieved": pages, "rank": rank,
           "hit": rank > 0, "mrr": round(1 / rank, 3) if rank else 0.0,
           "coverage": round(cover, 3), "refused": msgs is None,
           "faithfulness": None, "relevance": None, "answer": ""}
    if msgs is not None:
        reply = llm.chat(msgs)
        row["answer"] = reply[:300]
        row["faithfulness"], row["relevance"] = _judge(question, reply, ctx)
    row["latency"] = round(time.time() - t0, 1)
    return row