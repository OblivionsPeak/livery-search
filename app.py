"""Livery Search — local web UI.

    python app.py          ->  http://localhost:4770

Everything runs locally: the index, the CLIP text encoder, and the thumbnails. No
account, no network calls, nothing leaves the machine.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

from liverysearch.embed import THUMB_DIR
from liverysearch.index import get_index

PORT = 4770

app = Flask(__name__)


def _filters():
    """Pull the shared filter args off the query string."""
    return {
        "car": request.args.get("car") or None,
        "car_class": request.args.get("class") or None,
        "kind": request.args.get("kind") or None,
    }


def _limit(default=60, cap=300):
    try:
        return max(1, min(int(request.args.get("limit", default)), cap))
    except (TypeError, ValueError):
        return default


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/thumb/<path:name>")
def thumb(name):
    # Explicit mimetype: Windows often has no .webp entry in the mimetypes registry,
    # so Flask would otherwise serve these as application/octet-stream.
    return send_from_directory(THUMB_DIR, name, max_age=86400, mimetype="image/webp")


@app.route("/api/facets")
def api_facets():
    index = get_index()
    facets = index.facets()
    facets["model"] = index.meta.get("model")
    return jsonify(facets)


@app.route("/api/search")
def api_search():
    query = (request.args.get("q") or "").strip()
    index = get_index()
    if not query:
        return jsonify({"results": index.browse(limit=_limit(), **_filters()), "query": ""})
    results = index.search(query, limit=_limit(), **_filters())
    return jsonify({"results": results, "query": query, "expanded": index.expand(query)})


@app.route("/api/similar")
def api_similar():
    livery_id = request.args.get("id", "")
    try:
        results = get_index().similar(livery_id, limit=_limit(), **_filters())
    except KeyError:
        return jsonify({"error": f"unknown livery: {livery_id}"}), 404
    return jsonify({"results": results, "source": livery_id})


@app.route("/api/duplicates")
def api_duplicates():
    try:
        threshold = float(request.args.get("threshold", 0.97))
    except ValueError:
        threshold = 0.97
    clusters = get_index().duplicates(threshold=threshold)
    return jsonify(
        {
            "clusters": clusters[:100],
            "cluster_count": len(clusters),
            "redundant_files": sum(len(group) - 1 for group in clusters),
        }
    )


@app.route("/api/reveal")
def api_reveal():
    """Open the livery's folder in Explorer with the file selected."""
    livery_id = request.args.get("id", "")
    index = get_index()
    match = next((item for item in index.liveries if item["id"] == livery_id), None)
    if not match:
        return jsonify({"error": "unknown livery"}), 404
    path = Path(match["path"])
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", str(path)])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path.parent)])
    return jsonify({"ok": True, "path": str(path)})


if __name__ == "__main__":
    try:
        index = get_index()
        print(f"Livery Search — {len(index.liveries)} liveries indexed ({index.meta.get('model')})")
    except FileNotFoundError as exc:
        print(f"\n{exc}\n")
        raise SystemExit(1)

    url = f"http://localhost:{PORT}"
    print(f"  -> {url}\n")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=PORT, debug=False)
