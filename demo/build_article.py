"""Build the static article from the published task scores and paper Tables 2–3."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "benchmark"
ASSETS = ROOT / "docs/assets"
# Use the labels in Table 1. The 32B file has a legacy 30B filename.
MODELS = {
    "human": "Human",
    "gpt-5_": "GPT-5",
    "gpt-5-mini": "GPT-5 Mini",
    "gpt-5-nano": "GPT-5 Nano",
    "Claude4_5_Sonnet": "Claude 4.5 Sonnet",
    "Claude4_5_Opus": "Claude 4.5 Opus",
    "GeminiFlash3": "Gemini 3 Flash",
    "InternVL3-38B": "InternVL3-38B",
    "InternVL3-8B": "InternVL3-8B",
    "Llama-3.2": "Llama 3.2 11B",
    "Qwen2.5-VL-30B": "Qwen2.5-VL-32B",
    "Qwen2.5-VL-3B-": "Qwen2.5-VL-3B",
    "Qwen2.5-VL-7B": "Qwen2.5-VL-7B",
    "Qwen3-30B": "Qwen3-VL-30B",
    "Qwen3-VL-235B": "Qwen3-VL-235B",
    "Qwen3-VL-4B": "Qwen3-VL-4B",
    "Qwen3-VL-8B": "Qwen3-VL-8B",
    "molmo2-4B": "Molmo2-4B",
    "molmo2-8B": "Molmo2-8B",
    "molmo2-O-7B": "Molmo2-O-7B",
}

# Paper Table 2. Each row gives the IID average, five held-out scores and their mean.
HELD = [
    "Positional Count",
    "Tiles Recoloring",
    "Wallpaper Groups",
    "Sequence Multi-Column Arithmetic",
    "Tiles Composition",
]
INTERNAL = {
    "Qwen3-VL-4B": [[30.6, 31, 10, 38, 23, 22, 24.8], [44.0, 37, 10, 50, 32, 39, 33.6]],
    "Qwen3-VL-8B": [[32.3, 23, 15, 39, 26, 29, 26.4], [44.6, 33, 12, 45, 25, 37, 30.4]],
    "Qwen2.5-VL-7B": [
        [25.5, 14, 8, 28, 27, 31, 21.6],
        [42.6, 30, 10, 33, 29, 32, 26.8],
    ],
    "Qwen2.5-VL-3B": [[20.6, 15, 9, 23, 25, 21, 18.6], [32.0, 29, 3, 27, 34, 20, 22.6]],
}


def rows(path):
    with path.open(encoding="utf-8") as source:
        return list(csv.reader(source, delimiter="\t"))[1:]


def build():
    files = list((TABLES / "table1").glob("*_per_task.tsv"))
    groups = [row[0] for row in rows(TABLES / "table1/gpt-5_mmr_gpt5score_group.tsv")]
    data = {}
    for prefix, name in MODELS.items():
        (path,) = [p for p in files if p.name.startswith(prefix)]
        for i, (task, score, n) in enumerate(rows(path)):
            if task == "Overall":
                continue
            # Task order in Table 1 follows the paper's numbered inventory.
            group = groups[sum(i >= boundary for boundary in (5, 10, 14, 20))]
            t = data.setdefault(task, dict(group=group, scores={}))
            assert t["group"] == group and name not in t["scores"]
            if name == "Human":
                t["n"] = int(n)
            else:
                assert int(n) == 100
            t["scores"][name] = round(float(score) * 100, 3)
    examples = json.loads((ASSETS / "demo/examples.json").read_text())["examples"]
    for ex in examples:
        label = ex["title"]
        name = "Venn Diagram Count" if label == "Venn Diagram" else label
        data[name]["task"] = ex["task"]
    assert len(data) == 25 and len(files) == len(MODELS)
    tasks = [dict(title=name, **row) for name, row in data.items()]
    for t in tasks:
        assert len(t["scores"]) == len(MODELS)
        assert sum(e["task"] == t["task"] for e in examples) == 8
    external = {
        name: list(map(float, scores))
        for name, *scores in rows(TABLES / "table3/table3_scores.tsv")
    }
    return dict(tasks=tasks, held=HELD, internal=INTERNAL, external=external)


if __name__ == "__main__":
    (ASSETS / "study.json").write_text(
        json.dumps(build(), indent=2) + "\n", encoding="utf-8"
    )
