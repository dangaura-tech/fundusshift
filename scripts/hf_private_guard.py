"""Keep the authorized dataset private using HF_TOKEN only from the environment."""
import json
import os
from pathlib import Path
import urllib.error
import urllib.request

REPO = "le-dang1haha/FundusShift"

def request(path, method="GET", payload=None):
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is missing from the job environment")
    req = urllib.request.Request("https://huggingface.co" + path, method=method,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        # Never dump request headers, response bodies or credentials.
        raise RuntimeError(f"Hugging Face request failed: HTTP {exc.code}") from None

def ensure_private():
    info = request("/api/datasets/" + REPO)
    before = {"repo_id": REPO, "legacy_revision": info.get("sha"), "private_before": info.get("private"), "legacy_file_count": len(info.get("siblings", []))}
    if info.get("private") is not True:
        request("/api/datasets/" + REPO + "/settings", "PUT", {"private": True})
    info = request("/api/datasets/" + REPO)
    if info.get("private") is not True:
        raise RuntimeError("Private visibility could not be verified; upload is prohibited")
    before["private_verified"] = True
    Path("work").mkdir(exist_ok=True)
    Path("work/hf_private_status.json").write_text(json.dumps(before, indent=2)+"\n")
    print(json.dumps(before))
    return info

if __name__ == "__main__":
    ensure_private()
