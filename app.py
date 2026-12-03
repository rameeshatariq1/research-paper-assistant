import io
from gtts import gTTS
import os, json, sqlite3, uuid
from dotenv import load_dotenv
load_dotenv()
from flask import Flask, render_template, request, jsonify, abort, send_file, redirect
import pdf_utils, rag, llm, arxiv_search

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024
UPLOAD = "data/uploads"
os.makedirs(UPLOAD, exist_ok=True)
DB = "data/app.db"

def db():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    return c

with db() as c:
    c.execute("""CREATE TABLE IF NOT EXISTS papers(
        id TEXT PRIMARY KEY, title TEXT, filename TEXT,
        pages INTEGER, chunks INTEGER, created TEXT DEFAULT CURRENT_TIMESTAMP)""")
    for col in ("authors", "year", "venue", "url"):
        try:
            c.execute(f"ALTER TABLE papers ADD COLUMN {col} TEXT")
        except sqlite3.OperationalError:
            pass

def save_paper(pid, path, filename, meta=None):
    meta = meta or {}
    title, pages = pdf_utils.extract(path)
    n = rag.index(pid, pages)
    with db() as c:
        c.execute("INSERT INTO papers(id,title,filename,pages,chunks,authors,year,venue,url) VALUES(?,?,?,?,?,?,?,?,?)",
                  (pid, meta.get("title") or title, filename, len(pages), n,
                   meta.get("authors", ""), meta.get("year", ""), meta.get("venue", ""), meta.get("url", "")))

# ---------- pages ----------
@app.route("/")
def index():
    with db() as c:
        papers = c.execute("SELECT * FROM papers ORDER BY created DESC").fetchall()
    return render_template("index.html", papers=papers)

@app.route("/paper/<pid>")
def paper(pid):
    with db() as c:
        p = c.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()
    if not p:
        abort(404)
    return render_template("paper.html", p=p)

@app.route("/search")
def search_page():
    return render_template("search.html")

@app.route("/compare")
def compare_page():
    with db() as c:
        papers = c.execute("SELECT id,title,pages FROM papers ORDER BY created DESC").fetchall()
    return render_template("compare.html", papers=papers)

# ---------- upload / files ----------
@app.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    if not f or not f.filename.lower().endswith(".pdf"):
        return jsonify(error="Please upload a PDF file"), 400
    pid = uuid.uuid4().hex[:12]
    path = os.path.join(UPLOAD, f"{pid}.pdf")
    f.save(path)
    try:
        save_paper(pid, path, f.filename)
    except Exception as e:
        return jsonify(error=f"Could not read this PDF: {e}"), 500
    return jsonify(url=f"/paper/{pid}")

@app.route("/pdf/<pid>")
def pdf(pid):
    path = os.path.join(UPLOAD, f"{pid}.pdf")
    if not os.path.exists(path):
        abort(404)
    return send_file(path, mimetype="application/pdf")

@app.route("/delete/<pid>", methods=["POST"])
def delete(pid):
    with db() as c:
        c.execute("DELETE FROM papers WHERE id=?", (pid,))
    try:
        rag.client.delete_collection(f"p_{pid}")
        os.remove(os.path.join(UPLOAD, f"{pid}.pdf"))
    except Exception:
        pass
    return redirect("/")

# ---------- AI APIs ----------
@app.route("/api/chat/<pid>", methods=["POST"])
def chat(pid):
    d = request.get_json()
    try:
        reply, sources = rag.answer(pid, d["question"], d.get("level", "student"),
                                    d.get("lang", "english"), d.get("history"))
        return jsonify(reply=reply, sources=sources)
    except Exception as e:
        return jsonify(error=str(e)), 500

@app.route("/api/task/<kind>/<pid>", methods=["POST"])
def task(kind, pid):
    if kind not in rag.TASKS:
        abort(404)
    d = request.get_json() or {}
    try:
        return jsonify(rag.structured(pid, kind, d.get("level", "student"), d.get("lang", "english")))
    except Exception as e:
        return jsonify(error=str(e)), 500

# ---------- arXiv ----------
@app.route("/api/search")
def api_search():
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify(results=[])
    try:
        return jsonify(results=arxiv_search.search(q))
    except Exception as e:
        return jsonify(error=f"arXiv search failed: {e}"), 500

@app.route("/api/import", methods=["POST"])
def api_import():
    d = request.get_json()
    pid = uuid.uuid4().hex[:12]
    path = os.path.join(UPLOAD, f"{pid}.pdf")
    try:
        arxiv_search.download(d["id"], path)
        save_paper(pid, path, f"arXiv_{d['id'].replace('/', '_')}.pdf", {
            "title": d["title"], "authors": "; ".join(d["authors"]),
            "year": d["year"], "url": d["url"], "venue": "arXiv"})
    except Exception as e:
        return jsonify(error=f"Import failed: {e}"), 500
    return jsonify(url=f"/paper/{pid}")

# ---------- citation metadata ----------
@app.route("/api/meta/<pid>", methods=["POST"])
def meta(pid):
    path = os.path.join(UPLOAD, f"{pid}.pdf")
    if not os.path.exists(path):
        abort(404)
    try:
        first = pdf_utils.fitz.open(path)[0].get_text("text")[:3000]
        out = json.loads(llm.chat([
            {"role": "system", "content": "Extract bibliographic data from the first page of a paper. "
             'Return JSON only: {"title": "", "authors": ["First Last"], "year": "", "venue": ""}. '
             "Use empty strings if unknown. Do not guess."},
            {"role": "user", "content": first}], temperature=0, json_mode=True))
        authors = out.get("authors", [])
        authors = "; ".join(authors) if isinstance(authors, list) else str(authors)
        res = {"title": out.get("title", ""), "authors": authors,
               "year": str(out.get("year", "")), "venue": out.get("venue", "")}
        with db() as c:
            c.execute("UPDATE papers SET authors=?, year=?, venue=? WHERE id=?",
                      (res["authors"], res["year"], res["venue"], pid))
        return jsonify(res)
    except Exception as e:
        return jsonify(error=str(e)), 500

# ---------- compare ----------
@app.route("/api/compare", methods=["POST"])
def api_compare():
    d = request.get_json() or {}
    ids = d.get("ids", [])[:4]
    if len(ids) < 2:
        return jsonify(error="Select at least 2 papers"), 400
    with db() as c:
        rows = [c.execute("SELECT id,title FROM papers WHERE id=?", (i,)).fetchone() for i in ids]
    rows = [r for r in rows if r]
    try:
        return jsonify(rag.compare([(r["id"], r["title"]) for r in rows],
                                   d.get("mode", "table"), d.get("lang", "english")))
    except Exception as e:
        return jsonify(error=str(e)), 500

@app.route("/api/tts", methods=["POST"])
def tts():
    d = request.get_json() or {}
    text = (d.get("text") or "").strip()[:1500]
    if not text:
        return jsonify(error="No text"), 400
    code = "ur" if d.get("lang") == "urdu" else "en"
    try:
        buf = io.BytesIO()
        gTTS(text=text, lang=code).write_to_fp(buf)
        buf.seek(0)
        return send_file(buf, mimetype="audio/mpeg")
    except Exception as e:
        return jsonify(error=str(e)), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)