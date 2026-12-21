"""Build a corpus of research-paper abstracts and screen it with local language models on the GPU.

Step 1 pulls titles and abstracts from the public OpenAlex index for a list of search phrases.
Step 2 asks local Ollama models (Qwen, Nemotron) to tag each abstract: is it about airfoil or
wing aerodynamic design, and which flow conditions and drag figures does the abstract state.
The tags are LEADS ONLY. Small models misread numbers, so nothing here enters the benchmark
until it has been checked against the paper itself.
"""
import argparse
import json
import sqlite3
import time
import urllib.parse
import urllib.request
from pathlib import Path

QUERIES = ["transonic airfoil shape optimization", "supercritical airfoil design drag", "RAE 2822 optimization",
           "aerodynamic shape optimization adjoint airfoil", "airfoil surrogate model deep learning transonic",
           "airfoil dataset machine learning RANS", "natural laminar flow transonic airfoil design",
           "wing aerodynamic shape optimization Common Research Model", "trim drag wing optimization pitching moment",
           "shock control bump airfoil", "airfoil inverse design generative model", "transonic buffet airfoil RANS",
           "multi-fidelity aerodynamic optimization airfoil", "blended wing body aerodynamic optimization",
           "wing twist optimization induced drag", "neural network airfoil drag prediction", "airfoil parameterization CST",
           "robust airfoil optimization uncertainty transonic", "high aspect ratio wing transport aircraft drag reduction"]
PROMPT = """You are screening research abstracts for an aircraft wing design project.
Return ONLY a JSON object with these keys:
"relevant": true if the paper is about airfoil or wing aerodynamic design, optimization, or aerodynamic datasets, else false
"topic": one of "airfoil optimization", "wing optimization", "dataset or surrogate model", "experiment", "other"
"airfoil": baseline airfoil or wing name if stated, else null
"mach": Mach number if stated, else null
"lift_coefficient": lift coefficient if stated, else null
"reynolds": Reynolds number if stated, else null
"drag_reduction_percent": drag reduction in percent if stated, else null
"drag_counts": final drag in counts if stated, else null
"dataset_size": number of shapes or simulations if a dataset is described, else null
Use null when the abstract does not state a value. Do not guess.

Title: {title}
Abstract: {abstract}"""


def fetch(url, data=None, timeout=120):
    request = urllib.request.Request(url, data=data, headers={"User-Agent": "research-corpus-builder",
                                                              "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", "replace"))


def harvest(db, per_query):
    for query in QUERIES:
        cursor, got = "*", 0
        while cursor and got < per_query:
            url = ("https://api.openalex.org/works?per-page=200&select=id,doi,title,publication_year,cited_by_count,"
                   "abstract_inverted_index,primary_location&search=" + urllib.parse.quote(query)
                   + "&cursor=" + urllib.parse.quote(cursor))
            try:
                page = fetch(url)
            except Exception as error:
                print("harvest error", query, error, flush=True)
                time.sleep(20)
                break
            for work in page.get("results", []):
                index = work.get("abstract_inverted_index") or {}
                words = sorted((pos, word) for word, places in index.items() for pos in places)
                abstract = " ".join(word for _, word in words)
                if len(abstract) < 200:
                    continue
                source = ((work.get("primary_location") or {}).get("source") or {}).get("display_name")
                db.execute("INSERT OR IGNORE INTO papers(id,doi,title,year,cited,venue,abstract,query) VALUES(?,?,?,?,?,?,?,?)",
                           (work["id"], work.get("doi"), work.get("title"), work.get("publication_year"),
                            work.get("cited_by_count"), source, abstract, query))
            db.commit()
            got += len(page.get("results", []))
            cursor = (page.get("meta") or {}).get("next_cursor")
            time.sleep(1.0)
        print("harvested", query, db.execute("SELECT count(*) FROM papers").fetchone()[0], flush=True)


def screen(db, models, out):
    todo = db.execute("SELECT id,title,abstract FROM papers WHERE tags IS NULL ORDER BY cited DESC").fetchall()
    for n, (pid, title, abstract) in enumerate(todo):
        if (out / "STOP").exists():
            break
        model = models[n % len(models)]
        body = json.dumps({"model": model, "prompt": PROMPT.format(title=title, abstract=abstract[:3500]),
                           "format": "json", "stream": False, "options": {"temperature": 0, "num_ctx": 4096}}).encode()
        try:
            answer = fetch("http://127.0.0.1:11434/api/generate", data=body, timeout=300)["response"]
            json.loads(answer)
        except Exception as error:
            answer = json.dumps({"error": str(error)[:200]})
        db.execute("UPDATE papers SET tags=?, model=? WHERE id=?", (answer, model, pid))
        db.commit()
        if n % 50 == 0:
            print("screened", n, "of", len(todo), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-query", type=int, default=3000)
    parser.add_argument("--models", nargs="+", default=["qwen3:4b-instruct-2507-q4_K_M", "nemotron-3-nano:4b"])
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.out / "papers.sqlite3", timeout=60)
    db.execute("CREATE TABLE IF NOT EXISTS papers(id TEXT PRIMARY KEY, doi TEXT, title TEXT, year INTEGER, cited INTEGER,"
               "venue TEXT, abstract TEXT, query TEXT, tags TEXT, model TEXT)")
    harvest(db, args.per_query)
    screen(db, args.models, args.out)
    print("done", db.execute("SELECT count(*), count(tags) FROM papers").fetchone())


if __name__ == "__main__":
    raise SystemExit(main())
