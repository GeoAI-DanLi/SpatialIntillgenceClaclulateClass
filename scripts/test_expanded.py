import os

import httpx

base = os.environ.get("BASE", "http://127.0.0.1:8000")
c = httpx.Client(base_url=base)
ds = c.post("/api/datasets/sample", json={"key": "breast_cancer"}).json()
body = {
    "dataset_id": ds["id"],
    "algorithm_id": "naive_bayes",
    "target": "diagnosis",
    "features": None,
    "params": {},
    "preprocessing": {"missing": "median", "scaling": "standard", "test_size": 0.25, "cv": 5, "seed": 42},
}
r = c.post("/api/experiments", json=body)
print("status", r.status_code)
if r.status_code != 200:
    print(r.text[:500])
    raise SystemExit(1)
d = r.json()
print("charts", len(d["charts"]))
print("chart ids", [x["id"] for x in d["charts"]])
print("table ids", [x["id"] for x in d["tables"]["items"]])
print("model", d["model"]["estimator"], "iter", d["model"].get("n_iter"))
print("sections", [s["title"] for s in d["explanation"]["sections"]])
h = c.get("/api/experiments/%s/report" % d["id"])
print("html", h.status_code, len(h.content))
w = c.get("/api/experiments/%s/report?format=docx" % d["id"])
print("docx", w.status_code, len(w.content))
