"""Fetch the version-pinned public arXiv test abstracts without downloading PDFs."""
import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import httpx

CASES = Path(__file__).with_name("cases-v1.json")
URL = "https://export.arxiv.org/api/query"
LANDING = "https://arxiv.org/abs/"
NS = {"a": "http://www.w3.org/2005/Atom"}


def suite(version):
    if version == "v4":
        # Reuse the exact version manifest and promote only the previously sealed questions.
        pool = suite("v3")
        extra = json.loads(CASES.with_name("cases-v4.json").read_text(encoding="utf8"))
        sealed = [dict(c, split="holdout") for c in pool["cases"] if c["split"] == "reserve"]
        return {**pool, "version": extra["version"], "cases": sealed + extra["cases"]}
    if version in ("v3", "v5"):
        return json.loads(CASES.with_name(f"cases-{version}.json").read_text(encoding="utf-8"))
    data = json.loads(CASES.read_text(encoding="utf-8"))
    if version == "v1":
        return data
    extension = json.loads(CASES.with_name("cases-v2.json").read_text(encoding="utf-8"))
    if version != "v2" or data["papers"].keys() & extension["extra_versions"].keys():
        raise ValueError("Invalid suite or conflicting pinned paper versions")
    return {"version": extension["version"], "as_of": extension["as_of"],
            "papers": {**data["papers"], **extension["extra_versions"]},
            "cases": data["cases"] + extension["cases"]}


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


def read_landing(client, pid, version, as_of):
    from neuroei.discovery_citations import arxiv_landing_record

    response = client.get(LANDING + pid + version)
    response.raise_for_status()
    paper = arxiv_landing_record(response.text, pid + version)
    if not paper.abstract:
        raise ValueError(f"Missing abstract for {pid}{version}")
    return {**paper.model_dump(mode="json"), "discovered_at": as_of}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=["v1", "v2", "v3", "v4", "v5"], default="v1")
    parser.add_argument("--source", choices=["api", "landing"], default="api")
    args = parser.parse_args()
    fixture = suite(args.suite)
    expected = fixture["papers"]
    ids = [pid + version for pid, version in sorted(expected.items())]
    papers = {}
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        if args.source == "landing":
            for index, (pid, version) in enumerate(sorted(expected.items())):
                if index:
                    time.sleep(3)
                papers[pid] = read_landing(client, pid, version, fixture["as_of"])
        else:
            for start in range(0, len(ids), 10):
                papers.update(read_batch(client, ids[start:start + 10], fixture["as_of"]))
                if start + 10 < len(ids):
                    time.sleep(3)
    if {pid: row["version"] for pid, row in papers.items()} != expected:
        raise ValueError("arXiv result does not match the exact frozen paper versions")
    result = {"cases_version": fixture["version"], "source": LANDING if args.source == "landing" else URL,
              "papers": papers,
              "fetched_at": datetime.now(UTC).isoformat()}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
