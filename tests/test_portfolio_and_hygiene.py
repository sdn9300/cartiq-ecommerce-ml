"""Tests for centralized configuration, Jupyter notebooks, and repository hygiene/governance."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from src.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_load_default_yaml_config() -> None:
    cfg = load_config()
    assert cfg["project"]["name"] == "CartIQ"
    assert cfg["project"]["non_commercial_research_only"] is True
    assert cfg["purchase_intent"]["checkpoints"] == [0, 2, 4, 6, 8, 10]
    assert cfg["purchase_intent"]["thresholds"]["operational_f1"] == 0.25
    assert cfg["recommender"]["blend_weights"]["alpha_behaviour"] == 0.92


def test_notebooks_are_valid_json_and_syntactically_clean() -> None:
    nb_paths = sorted((PROJECT_ROOT / "notebooks").glob("*.ipynb"))
    assert len(nb_paths) >= 2
    for nb_path in nb_paths:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 2
        for cell in code_cells:
            source = "".join(cell["source"])
            ast.parse(source)


def test_gitignore_and_dockerignore_protect_restricted_assets() -> None:
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

    for pattern in ("/data/*", "*.parquet", "*.csv", "/models/", "/mlruns/", "/logs/", "SESSION_AUDIT_LOG.md"):
        assert pattern in gitignore, f"Missing {pattern} in .gitignore"

    for pattern in ("/data/", "/models/", "/mlruns/", "/logs/", "SESSION_AUDIT_LOG.md"):
        assert pattern in dockerignore, f"Missing {pattern} in .dockerignore"

    # Regression check: root-anchored ignores must never hide src/models package
    assert "\nmodels/\n" not in gitignore
    assert "\nmodels/\n" not in dockerignore
    assert "SESSION_AUDIT_LOG.md" not in readme
