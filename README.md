<div align="center">

# LifeTrail: Benchmarking Multimodal Memory, Personalization, and Proactive Assistance over Long-Horizon Real-World Life Traces

<a href="https://looki-ai.github.io/lifetrail.github.io/">
    <img src="https://img.shields.io/badge/Leaderboard-%231e37ff?style=for-the-badge" alt="Leaderboard"></a>
<a href="https://arxiv.org/abs/2612.09085">
    <img src="https://img.shields.io/badge/arXiv-%23FF2442?style=for-the-badge" alt="arXiv"></a>
<a href="https://huggingface.co/datasets/LifeTrail/LifeTrail-dataset">
    <img src="https://img.shields.io/badge/Dataset-%2300B4D8?style=for-the-badge" alt="Dataset"></a>
<a href="https://huggingface.co/datasets/LifeTrail/LifeTrail-traces">
    <img src="https://img.shields.io/badge/Traces-%236C5CE7?style=for-the-badge" alt="Traces"></a>

</div>

LifeTrail evaluates how well AI agents use months of a user's life records. Each question is a task in the standard [Harbor](https://docs.harborframework.com) format.

The public version is text only and de-identified, so its scores cannot be compared with those in the [paper](https://arxiv.org/abs/2612.09085).

## Setup

You need Python 3.12+, `uv`, Docker and access to the [dataset](https://huggingface.co/datasets/LifeTrail/LifeTrail-dataset).

```bash
git clone https://github.com/looki-ai/LifeTrail && cd LifeTrail
uv sync --extra agents

# download the data (0.5 GB)
uv run hf auth login
uv run hf download LifeTrail/LifeTrail-dataset --repo-type dataset --local-dir data

# create the 100 Harbor tasks (0.4 GB)
uv run lifetrail --source-dir data --output-dir datasets/lifetrail
```

Set the endpoints. Both must be OpenAI-compatible, and the second must serve `doubao-embedding-vision-251215`.

```bash
export OPENAI_BASE_URL="https://your-endpoint/v1"
export OPENAI_API_KEY="your_api_key"
export EMBEDDING_BASE_URL="https://your-endpoint/v1"
export EMBEDDING_API_KEY="your_embedding_key"
```

## Run

Embed the records once, then run `agentic-rag`:

```bash
uv run lifetrail-embed --source-dir data --store vectors.sqlite

uv run harbor run -p datasets/lifetrail -k 3 -n 8 --job-name agentic-rag \
  -a lifetrail.agents:AgenticRAG -m openai/<model> \
  --ak vectors=vectors.sqlite \
  --ak reasoning_effort=high --ak 'request={"max_completion_tokens": 64000}'
```

For OpenAI models, use `--ak api=responses --ak 'request={"max_output_tokens": 64000}'` to keep the reasoning between tool calls.

Harbor prints the mean reward, which is the accuracy. To browse the results and trajectories:

```bash
uv run harbor view jobs
```

## Other baselines

Replace the agent and its `--ak` options in the command above:

| Baseline | `-a lifetrail.agents:` | Options |
|---|---|---|
| `naive-rag` | `NaiveRAG` | `--ak vectors=vectors.sqlite` |
| `amem` | `AMem` | `--ak vectors=vectors.sqlite --ak banks=banks` |
| `mem0` | `Mem0` | `--ak vectors=vectors.sqlite --ak banks=banks` |
| `memfit` | `MemFit` | `--ak source=MemFit --ak vectors=memfit.sqlite --ak replies=replies.sqlite` |
| `no-evidence` | `NoEvidence` | |
| `summaries` | `Summaries` | |
| `gold-evidence` | `GoldEvidence` | `--ak dataset=datasets/lifetrail` |

`amem` and `mem0` first need a memory bank for each user. For `mem0`, use `--system mem0`:

```bash
uv sync --extra memory
uv run lifetrail-bank --system amem --source-dir data --output banks \
  --store vectors.sqlite --replies replies.sqlite
```

`memfit` needs the code of its authors:

```bash
uv sync --extra memfit
git clone https://github.com/mitchellpiehl/MemFit
git -C MemFit checkout a0ea0112615aa5cd9364d7a7afec0bee10825977
```

All three write their memories with `qwen3.8-flash` by default, so your endpoint must serve it.

## More questions

The dataset has 940 extra questions. Pass `--extra` to `lifetrail`, `lifetrail-embed` and `lifetrail-bank` to add them (3.3 GB of tasks), and give `lifetrail-bank` a new `--output` folder.

## License

The code is released under [CC BY-NC 4.0](LICENSE), like the dataset and the traces. The A-MEM prompts are under the MIT License, see [NOTICE](NOTICE).

## Citation

```bibtex
@misc{wang2026lifetrail,
  title         = {LifeTrail: Benchmarking Multimodal Memory, Personalization, and Proactive Assistance over Long-Horizon Real-World Life Traces},
  author        = {Zixuan Wang and Dayu Yue and Yilin Gui and Yufeng Zhou and Bocong Liu and Miao Liu},
  year          = {2026},
  eprint        = {2612.09085},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.09085}
}
```
