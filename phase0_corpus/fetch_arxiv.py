import requests
import feedparser
import csv
import time

url = "http://export.arxiv.org/api/query"

scenario = [
    'all:"Wigner\'s friend"',
    'all:"extended Wigner\'s friend"',
    'all:"local friendliness"',
    'all:"absoluteness of observed events"',
    'all:"observer-independent facts"',
    'all:Frauchiger AND all:Renner',
    'all:"Hardy\'s paradox"',
]

methods = [
    'all:"facets" AND all:"no-signalling"',
    'all:"entropic inequalities" AND cat:quant-ph',
    'all:"PR box" OR all:"Popescu-Rohrlich"',
    'all:"causal inference" AND cat:quant-ph',
    'all:"convex polytope" AND cat:quant-ph',
    'all:"quantum causal models"',
    'all:"local polytope"',
    'all:"inflation technique"',
    'all:"Fine\'s theorem"',
    'all:"exclusivity graph"',
    'all:"no-signalling polytope" OR all:"no-signaling polytope"',
    'all:"extremal points" AND all:"no-signalling"',
    'all:"semidefinite programming" AND all:"Bell inequalities"',
    'all:"quantum set" AND all:"Bell inequalities"',
    'all:"Bell polytope"',
    'all:"causal compatibility"',
    'all:"Bell inequalities" AND all:"linear programming"',
    'all:"graph approach" AND all:contextuality',
    'all:"noncontextuality polytope" OR all:"noncontextual polytope"',
    'all:"facet enumeration" AND cat:quant-ph',
]

negative_topics = [
    'all:"topological insulator"',
    'all:"gravitational wave" AND all:"black hole merger"',
    'all:"quantum error correction" AND all:"surface code"',
    'all:"reinforcement learning" AND all:"robotics"',
    'all:"image classification" AND all:"neural network"',
]

queries = [(q, 1) for q in scenario + methods] + [(q, 0) for q in negative_topics]

seen_ids = set()
all_rows = []

for q, label in queries:
    params = {
        "search_query": q,
        "start": 0,
        "max_results": 50,
    }
    try:
        response = requests.get(url, params=params, timeout=15)
    except requests.exceptions.RequestException as e:
        print(f"Query '{q}' FAILED: {e}")
        time.sleep(5)
        continue

    feed = feedparser.parse(response.text)

    new_count = 0
    for entry in feed.entries:
        if entry.id not in seen_ids:
            seen_ids.add(entry.id)
            all_rows.append([entry.id, entry.title, entry.summary, label])
            new_count += 1

    print(f"Query '{q}' (label={label}): found {len(feed.entries)} entries, {new_count} new")
    time.sleep(3)

with open("phase0_corpus/raw_papers.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "title", "summary", "label"])
    writer.writerows(all_rows)

print(f"\nTotal unique papers saved: {len(all_rows)}")