<h1 align="center"><img src="docs/assets/mark.svg" width="36" alt=""> SPHINX</h1>

<p align="center">
  <strong>A Synthetic Environment for Visual Perception and Reasoning</strong><br>
  CVPR 2026 Findings
</p>

<p align="center">
  <a href="https://maveryn.github.io/sphinx/"><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-14324a?style=for-the-badge"></a>
  <a href="https://arxiv.org/abs/2511.20814"><img alt="Paper" src="https://img.shields.io/badge/arXiv-2511.20814-b31b1b?style=for-the-badge"></a>
  <a href="https://huggingface.co/datasets/maveryn/sphinx"><img alt="Dataset" src="https://img.shields.io/badge/HuggingFace-Dataset-f59e0b?style=for-the-badge"></a>
  <a href="https://huggingface.co/collections/maveryn/sphinx-models"><img alt="Models" src="https://img.shields.io/badge/HuggingFace-Models-f59e0b?style=for-the-badge"></a>
  <a href="https://maveryn.github.io/sphinx/demo/"><img alt="Demo" src="https://img.shields.io/badge/Interactive-Demo-2563eb?style=for-the-badge"></a>
</p>

SPHINX generates visual puzzles with verifiable answers. Use it to test a
vision–language model, create training data, or reproduce our comparisons
across **25 tasks**. The release includes **32,000 training examples** and
**2,500 evaluation examples**. Across the 25 tasks, human participants
averaged **75.8%** accuracy and GPT-5 averaged **51.1%**. On counting the edges
of a colored path, the gap was particularly large (86.4% vs. 14.0%).

[Try a puzzle](https://maveryn.github.io/sphinx/#challenge) ·
[Compare human and model accuracy](https://maveryn.github.io/sphinx/#benchmark) ·
[Inspect model answers](https://maveryn.github.io/sphinx/#responses)

## Generate a puzzle

Install in a clean Python 3.10+ environment. The package shares the
`sphinx` import name with the documentation tool.

```bash
git clone https://github.com/maveryn/sphinx.git
cd sphinx
python -m pip install -e .
python -m sphinx.generate --out generated --tasks tiles_line_length --samples-per-task 1 --seed 42
```

Open `generated/tiles_line_length/sample_0000.png` and read its question
and answer in `metadata.jsonl` in the same folder. Run
`python -m sphinx.generate --list-tasks` to choose another task.

<details>
<summary>More generation options and tests</summary>

```bash
# Create examples for selected tasks
python -m sphinx.generate --out generated/tasks --samples-per-task 10 --tasks charts_pie shape_count transform_pair_infer

# Sample from the registry
python -m sphinx.engine --n 100 --out generated/random --workers 4

# Check all 25 generators
python -m sphinx.smoke --out smoke_outputs --samples-per-task 25 --seed 42

# Run the repository tests
python -m pip install pytest
python -m pytest
```

Use `--full-retries` with `sphinx.generate` for the original retry policy.
The default policy limits retries for expensive tasks.

</details>

## RLVR performance

We applied reinforcement learning with verifiable rewards (RLVR) to four
models on 20 task types. Each cell shows mean accuracy (%) **before → after**
training. The five held-out task types were absent from training.

| Model | 20 familiar tasks | 5 held-out tasks | 8 external benchmarks |
| --- | ---: | ---: | ---: |
| Qwen2.5-VL-3B | 20.6 → 32.0 | 18.6 → 22.6 | 51.3 → 51.9 |
| Qwen2.5-VL-7B | 25.5 → 42.6 | 21.6 → 26.8 | 56.4 → 57.5 |
| Qwen3-VL-4B | 30.6 → 44.0 | 24.8 → 33.6 | 64.1 → 66.9 |
| Qwen3-VL-8B | 32.3 → 44.6 | 26.4 → 30.4 | 66.4 → 68.8 |

Qwen3-VL-4B gained 8.8 percentage points on held-out tasks and 2.8 points
on external benchmarks. [Explore individual results](https://maveryn.github.io/sphinx/#training).

## Use the release

| Goal | Resources |
| --- | --- |
| Inspect the generators | [Source](src/sphinx/) · [Task gallery](https://maveryn.github.io/sphinx/#tasks) |
| Run the demo locally | [200-example subset](demo/) · [Static demo](docs/demo/) |
| Reproduce benchmark comparisons | [Human and model scores](benchmark/table1/) · [Transfer scores](benchmark/table3/) |
| Evaluate a trained model | [Qwen3-VL 4B](https://huggingface.co/maveryn/sphinx-qwen3-4b) · [Qwen3-VL 8B](https://huggingface.co/maveryn/sphinx-qwen3-8b) |

To preview the interactive article and demo locally, run
`python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open
[localhost:8000](http://localhost:8000/). After updating the benchmark
tables, regenerate the article data with `python demo/build_article.py`.

## Citation

[CVPR 2026 Findings paper and BibTeX](https://openaccess.thecvf.com/content/CVPR2026F/html/Alam_SPHINX_A_Synthetic_Environment_for_Visual_Perception_and_Reasoning_CVPRF_2026_paper.html) · [Copy citation](https://maveryn.github.io/sphinx/#BibTeX)
