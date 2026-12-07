"""Fetch the version-pinned public arXiv test abstracts without downloading PDFs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

import httpx

CASES = Path(__file__).with_name("cases-v1.json")
URL = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}


def read_batch(client, ids, as_of):
    response = client.get(URL, params={"id_list": ",".join(ids)})
    response.raise_for_status()
    for item in ET.fromstring(response.content).findall("a:entry", NS):
        uri = item.findtext("a:id", namespaces=NS)
        match = re.search(r"/abs/(\d{4}\.\d{4,5})(v\d+)$", uri)
        if not match:
            raise ValueError(f"Unexpected arXiv result identity {uri}")
        pid, version = match.groups()
        fields = {key: item.findtext(f"a:{key}", namespaces=NS)
                  for key in ("title", "summary", "published", "updated")}
        yield pid, {
            "paper_id": "arxiv:" + pid, "version": version, "title": " ".join(fields["title"].split()),
            "abstract": " ".join(fields["summary"].split()), "published": fields["published"],
            "updated": fields["updated"], "discovered_at": as_of, "sources": ["arxiv"], "is_preprint": True,
            "authors": [node.text for node in item.findall("a:author/a:name", NS)],
            "url": f"https://arxiv.org/abs/{pid}{version}",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fixture = json.loads(CASES.read_text(encoding="utf-8"))
    expected = fixture["papers"]
    ids = [pid + version for pid, version in sorted(expected.items())]
    papers = {}
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        for start in range(0, len(ids), 10):
            papers.update(read_batch(client, ids[start:start + 10], fixture["as_of"]))
            if start + 10 < len(ids):
                time.sleep(3)
    if {pid: row["version"] for pid, row in papers.items()} != expected:
        raise ValueError("arXiv result does not match the exact frozen paper versions")
    result = {"cases_version": fixture["version"], "source": URL, "papers": papers,
              "fetched_at": datetime.now(timezone.utc).isoformat()}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
