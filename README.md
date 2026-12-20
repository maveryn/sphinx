<h1 align="center"><img src="docs/assets/mark.svg" width="36" alt=""> SPHINX</h1>

<p align="center">
  <strong>A Synthetic Environment for Visual Perception and Reasoning</strong><br>
  CVPR 2026 Findings
</p>

<p align="center">
  <a href="https://maveryn.github.io/sphinx/"><img alt="Project Page" src="docs/assets/badges/project.svg"></a>
  <a href="https://arxiv.org/abs/2511.20814"><img alt="Paper" src="docs/assets/badges/paper.svg"></a>
  <a href="https://maveryn.github.io/sphinx/demo/"><img alt="Live Demo" src="docs/assets/badges/demo.svg"></a>
  <a href="https://huggingface.co/datasets/maveryn/sphinx"><img alt="Dataset" src="docs/assets/badges/dataset.svg"></a>
  <a href="https://huggingface.co/collections/maveryn/sphinx-models"><img alt="Models" src="docs/assets/badges/models.svg"></a>
</p>

SPHINX is a synthetic environment for evaluating and improving visual perception
and reasoning in vision–language models. Across **25 tasks**, human participants
averaged **75.8%** accuracy, compared with **51.1%** for GPT-5. After reinforcement
learning with verifiable rewards on **32,000 generated examples**, all four
models improved their mean accuracy by **4.0–8.8 percentage points** on five
held-out tasks and **0.6–2.8 points** across eight external benchmarks.

[![Six SPHINX puzzles showing spatial counting, rotation, path length, symmetry, chart comparison and shortest paths](docs/assets/figures/task-gallery.png)](https://maveryn.github.io/sphinx/#tasks)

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

We trained each model on 1,600 examples from each of 20 task types and
withheld the remaining five types. Each cell shows mean accuracy (%)
**before → after** reinforcement learning with verifiable rewards (RLVR).

| Model | 20 familiar tasks | 5 held-out tasks | 8 external benchmarks |
| --- | ---: | ---: | ---: |
| Qwen2.5-VL-3B | 20.6 → 32.0 | 18.6 → 22.6 | 51.3 → 51.9 |
| Qwen2.5-VL-7B | 25.5 → 42.6 | 21.6 → 26.8 | 56.4 → 57.5 |
| Qwen3-VL-4B | 30.6 → 44.0 | 24.8 → 33.6 | 64.1 → 66.9 |
| Qwen3-VL-8B | 32.3 → 44.6 | 26.4 → 30.4 | 66.4 → 68.8 |

Qwen3-VL-4B gained 8.8 percentage points on held-out tasks and 2.8 points
on external benchmarks. [Explore individual results](https://maveryn.github.io/sphinx/#training).

## Use the release

The [dataset](https://huggingface.co/datasets/maveryn/sphinx) includes 32,000 training examples and 2,500 evaluation examples.

| Goal | Resources |
| --- | --- |
| Inspect the generators | [Source](src/sphinx/) · [Task gallery](https://maveryn.github.io/sphinx/#tasks) |
| Run the demo locally | [200-example subset](demo/) · [Static demo](docs/demo/) |
| Check the paper’s results | [Table 1 · Human and model scores](benchmark/table1/) · [Table 2 · SPHINX transfer](benchmark/table2/table2_scores.tsv) · [Table 3 · External transfer](benchmark/table3/table3_scores.tsv) |
| Evaluate a trained model | [Qwen3-VL 4B](https://huggingface.co/maveryn/sphinx-qwen3-4b) · [Qwen3-VL 8B](https://huggingface.co/maveryn/sphinx-qwen3-8b) |

The Table 2 file transcribes the accuracies from [the paper](docs/assets/pdfs/main.pdf#page=7).
The `-RL` rows in Tables 2 and 3 identify the trained checkpoints.

To preview the interactive article and demo locally, run
`python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open
[localhost:8000](http://localhost:8000/). After updating the benchmark
tables, regenerate the article data with `python demo/build_article.py`.

## Star History

[![SPHINX Star History](https://api.star-history.com/svg?repos=maveryn/sphinx&type=date&legend=top-left)](https://www.star-history.com/#maveryn/sphinx&type=date&legend=top-left)

## Citation

If you use SPHINX in your research, please cite the paper.

```bibtex
@inproceedings{alam2026sphinx,
  title = {SPHINX: A Synthetic Environment for Visual Perception and Reasoning},
  author = {Alam, Md Tanvirul and Aggarwal, Saksham and Chae, Justin Yang and Rastogi, Nidhi},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Findings},
  pages = {9489--9499},
  year = {2026}
}
```

[CVPR 2026 Findings paper and BibTeX](https://openaccess.thecvf.com/content/CVPR2026F/html/Alam_SPHINX_A_Synthetic_Environment_for_Visual_Perception_and_Reasoning_CVPRF_2026_paper.html) · [Copy citation](https://maveryn.github.io/sphinx/#BibTeX)
