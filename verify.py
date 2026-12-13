"""Smoke-test a running SteelVision deployment with a real image."""
import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(base, path, body=None):
    with urlopen(Request(base + path, data=body), timeout=30) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    base = args.base.rstrip("/")
    body = args.image.read_bytes()
    assert request(base, "/health") == {"ready": True, "loaded": 4}
    with urlopen(base + "/", timeout=30) as page:
        assert b"SteelVision AI" in page.read()
    catalog = {item["id"]: item for item in request(base, "/api/models")}
    comparison = request(base, "/api/classify", body)["predictions"]
    assert len(comparison) == len(catalog) == 4
    assert {prediction["id"] for prediction in comparison} == set(catalog)
    for result in comparison:
        key = result["id"]
        single, = request(base, "/api/classify?model=" + key, body)["predictions"]
        assert single["scores"] == result["scores"]
        assert {score["label"] for score in single["scores"]} == set(catalog[key]["labels"])
        assert abs(sum(score["score"] for score in single["scores"]) - 1) < 0.0001
        benchmark = catalog[key]["benchmark"]
        assert benchmark["count"] == sum(map(sum, benchmark["matrix"])) == 180
        print(key, single["scores"][0], round(single["elapsed_ms"], 1), "ms")
    for path, content in (("/api/classify", b"invalid image"),
                          ("/api/classify?model=missing", body)):
        try:
            request(base, path, content)
        except HTTPError as error:
            assert error.code == 400
        else:
            raise AssertionError(f"Expected HTTP 400 from {path}")
    print("All four models passed the HTTP smoke test.")


if __name__ == "__main__":
    main()
