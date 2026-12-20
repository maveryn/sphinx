"""Keep the interactive figures in sync with the released benchmark."""

import json
import re
import runpy
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DATA = json.loads((DOCS / "assets/study.json").read_text(encoding="utf-8"))
EXAMPLES = json.loads((DOCS / "assets/demo/examples.json").read_text(encoding="utf-8"))[
    "examples"
]


def test_article_matches_tables():
    assert runpy.run_path(str(ROOT / "demo/build_article.py"))["build"]() == DATA
    tasks = DATA["tasks"]
    assert len(tasks) == 25
    assert sum(t["n"] for t in tasks) == 695
    assert [
        round(mean(t["scores"][name] for t in tasks), 1) for name in ["Human", "GPT-5"]
    ] == [75.8, 51.1]
    for name, pair in DATA["internal"].items():
        for scores, suffix in zip(pair, ["", "-RL"]):
            assert len(scores[1:-1]) == len(DATA["held"]) == 5
            assert round(mean(scores[1:-1]), 1) == scores[-1]
            external = DATA["external"][name + suffix]
            assert len(external) == 9
            assert abs(mean(external[:-1]) - external[-1]) < 0.1


def test_demo_and_opening_question():
    assert len(EXAMPLES) == len({e["id"] for e in EXAMPLES}) == 200
    for e in EXAMPLES:
        (image,) = e["media"]
        assert (DOCS / "demo" / image["src"].split("?")[0]).is_file()
        assert [p["model"] for p in e["predictions"]] == ["GPT-5", "GPT-5 Mini"]
    opening = next(e for e in EXAMPLES if e["id"] == "tiles_line_length__sample_1114")
    assert opening["answer"]["canonical"] == "5"
    assert all(not p["correct"] and "12" in p["answer"] for p in opening["predictions"])


def test_article_links():
    page = (DOCS / "index.html").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    fragments = re.findall(r"https://maveryn.github.io/sphinx/#([\w-]+)", readme)
    assert set(fragments) >= {
        "challenge",
        "benchmark",
        "responses",
        "tasks",
        "training",
    }
    for target in fragments + re.findall(r'href="#([\w-]+)"', page):
        assert page.count(f'id="{target}"') == 1
    for path in re.findall(r'(?:src|href)="(?!https:|#)([^"]+)"', page):
        assert (DOCS / path.split("?")[0]).exists()


def test_readme_training_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name, (base, trained) in DATA["internal"].items():
        external = DATA["external"]
        scores = [
            (base[0], trained[0]),
            (base[-1], trained[-1]),
            (external[name][-1], external[name + "-RL"][-1]),
        ]
        row = [name] + [f"{a:.1f} → {b:.1f}" for a, b in scores]
        assert "| " + " | ".join(row) + " |" in readme
