import urllib.parse, urllib.request
import xml.etree.ElementTree as ET

NS = {"a": "http://www.w3.org/2005/Atom"}
HEAD = {"User-Agent": "papyra/1.0 (student project)"}

def search(q, n=10):
    terms = " AND ".join(f"all:{w}" for w in q.split())
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": terms, "start": 0, "max_results": n, "sortBy": "relevance"})
    root = ET.fromstring(urllib.request.urlopen(urllib.request.Request(url, headers=HEAD), timeout=25).read())
    out = []
    for e in root.findall("a:entry", NS):
        full = e.find("a:id", NS).text.strip()
        out.append({
            "id": full.split("/abs/")[-1],
            "title": " ".join(e.find("a:title", NS).text.split()),
            "authors": [a.find("a:name", NS).text for a in e.findall("a:author", NS)],
            "year": e.find("a:published", NS).text[:4],
            "summary": " ".join(e.find("a:summary", NS).text.split())[:380] + "…",
            "url": full,
        })
    return out

def download(aid, dest):
    req = urllib.request.Request(f"https://arxiv.org/pdf/{aid}", headers=HEAD)
    data = urllib.request.urlopen(req, timeout=90).read()
    if not data.startswith(b"%PDF"):
        raise ValueError("arXiv did not return a PDF")
    with open(dest, "wb") as f:
        f.write(data)