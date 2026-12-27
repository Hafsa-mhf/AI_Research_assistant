import requests
import feedparser

url = "http://export.arxiv.org/api/query"
params = {
    "search_query": "all:Bell AND all:nonlocality",
    "start": 0,
    "max_results": 3,
}

response = requests.get(url, params=params)
print("Status code:", response.status_code)

feed = feedparser.parse(response.text)

print(f"Found {len(feed.entries)} entries\n")

for entry in feed.entries:
    print("Title:", entry.title)
    print("ID:", entry.id)
    print("Summary:", entry.summary[:200], "...")
    print("---")