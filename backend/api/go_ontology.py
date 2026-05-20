"""GO OBO parsing with on-disk JSON cache."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import obonet


_NAMESPACE_SHORT = {
    "molecular_function": "molecular_function",
    "biological_process": "biological_process",
    "cellular_component": "cellular_component",
}


def parse_obo(obo_path: Path) -> Dict[str, Dict[str, str]]:
    """Parse an OBO file into {go_id: {name, namespace}}."""
    graph = obonet.read_obo(str(obo_path))
    out: Dict[str, Dict[str, str]] = {}
    for go_id, data in graph.nodes(data=True):
        if not go_id.startswith("GO:"):
            continue
        ns = data.get("namespace", "unknown")
        out[go_id] = {
            "name": data.get("name", ""),
            "namespace": _NAMESPACE_SHORT.get(ns, "unknown"),
        }
    return out


def load_go_descriptions(obo_path: Path, cache_path: Path) -> Dict[str, Dict[str, str]]:
    """Load descriptions from JSON cache; fall back to parsing OBO and write cache."""
    if cache_path.exists() and cache_path.stat().st_mtime >= obo_path.stat().st_mtime:
        with cache_path.open() as f:
            return json.load(f)

    descriptions = parse_obo(obo_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w") as f:
        json.dump(descriptions, f)
    return descriptions


def lookup(go_descriptions: Dict[str, Dict[str, str]], go_id: str) -> Dict[str, str]:
    return go_descriptions.get(go_id, {"name": "", "namespace": "unknown"})
