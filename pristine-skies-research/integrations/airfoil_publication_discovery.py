"""Refresh the local candidate literature list from public Crossref metadata."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from urllib.error import HTTPError
from urllib.request import urlopen
from time import sleep

from ps.core import digest, save, utc
from .a71_dispatch import read_state
from .a71_pitch_search import BENCHMARK, verified_goal
from .airfoil_viscous_research import DRIVE, STORE
from .seagate_offload import SEAGATE_VOLUME, WindowsFiles, ensure_tree


QUERIES = (
    "airfoil aerodynamic shape optimization transonic aerodynamic drag pitching moment fixed lift",
    "airfoil separation constraint airfoil buffet multipoint optimization viscous RANS adjoint",
    "airfoil geometry optimization conditional inverse design surrogate differential evolution",
    "airfoil design optimization CFD pressure shock transonic CST RAE2822",
    "airfoil design optimization geometry parameterization wing transonic matched aerodynamic benchmark",
)


def works(query):
    rows = []
    crossref = "https://api.crossref.org/works?"
    for ordering in ("score", "published"):
        query_params = {"query.bibliographic": query, "rows": 24, "sort": ordering, "order": "desc",
                        "select": "DOI,title,author,published,container-title,URL"}
        if ordering == "published":
            query_params["filter"] = "from-pub-date:2024-01-01"
        try:
            with urlopen(crossref + urlencode(query_params), timeout=12) as body:
                rows.extend(json.load(body)["message"]["items"])
        except HTTPError as error:
            if error.code != 429:
                raise
            break
        sleep(.6)
    if rows:
        return rows

    query_params = {"search": query, "per-page": 24,
                    "select": "doi,title,publication_date,authorships,primary_location"}
    with urlopen("https://api.openalex.org/works?" + urlencode(query_params), timeout=12) as body:
        candidates = json.load(body)["results"]
    for record in candidates:
        doi = record.get("doi")
        if not doi or not doi.startswith("https://doi.org/"):
            continue
        date = record.get("publication_date")
        venue = (((record.get("primary_location") or {}).get("source") or {}).get("display_name"))
        rows.append({"DOI": doi.removeprefix("https://doi.org/"), "title": [record.get("title") or ""],
                     "published": {"date-parts": [list(map(int,date.split("-"))) if date else []]},
                     "container-title": [venue], "author": [
                         {"family": (person.get("author") or {}).get("display_name", "")}
                         for person in record.get("authorships", [])]})
    return rows


def main():
    api = WindowsFiles()
    if api.volume(DRIVE).casefold() != SEAGATE_VOLUME.casefold():
        raise RuntimeError("The registered Seagate research drive is unavailable")
    store = ensure_tree(DRIVE, STORE, create=False)
    if verified_goal(digest(BENCHMARK)):
        return 0
    path = store / "literature-candidates.json"
    previous = read_state(path, {})
    papers = {row["doi"]: row for row in previous.get("records", [])}
    errors = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = {query: pool.submit(works, query) for query in QUERIES}
        for query, task in tasks.items():
            try:
                rows = task.result()
            except (OSError, ValueError, KeyError) as error:
                errors[query] = str(error)
                continue
            for row in rows:
                doi = row.get("DOI", "").lower()
                title = (row.get("title") or [""])[0]
                if not doi.startswith("10.") or not title:
                    continue
                existing = papers.get(doi, {})
                date = (row.get("published", {}).get("date-parts") or [[]])[0]
                authors = [" ".join(part for part in (person.get("given"), person.get("family")) if part)
                           for person in row.get("author", [])]
                papers[doi] = {"doi": doi, "title": title, "date_parts": date, "authors": authors,
                               "venue": (row.get("container-title") or [None])[0],
                               "url": "https://doi.org/" + doi, "classification": "requires_primary_source_review",
                               "matched_queries": sorted(set(existing.get("matched_queries", []) + [query]))}

    result = {"schema": "pavana-airfoil-publication-discovery-v1", "updated_utc": utc(), "sources": ["https://api.crossref.org/", "https://api.openalex.org/"],
              "total": len(papers), "new": len(papers) - len(previous.get("records", [])), "errors": errors,
              "scope": "Publisher metadata candidates. Design eligibility and numerical benchmarks require primary-source review.",
              "records": sorted(papers.values(), key=lambda row: (row["date_parts"], row["doi"]), reverse=True)}
    save(path, result)
    print(json.dumps({key: result[key] for key in ("updated_utc", "total", "new", "errors")}), flush=True)
    return int(len(errors) == len(QUERIES))


if __name__ == "__main__":
    raise SystemExit(main())
