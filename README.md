# rl-text2sql

RL fine-tuning (GRPO, verifiable execution reward) of a small LLM
(Qwen2.5-Coder-0.5B-Instruct, later 1.5B) for text-to-SQL on Spider.
Goal: compare base model vs. RL model on a held-out test set
(execution accuracy, latency, cost per request).

## Setup

```bash
/opt/homebrew/bin/python3.12 -m venv .venv   # Python 3.12; 3.14 is too new for some wheels
.venv/bin/pip install -r requirements.txt
```

## Data (Spider)

The Hugging Face dataset `xlangai/spider` contains only questions and gold SQL,
**not the SQLite databases**, so it cannot be used for execution-based rewards.
We use the official Spider release from https://yale-lily.github.io/spider
(Google Drive file `1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J`, ~206 MB):

```bash
.venv/bin/python sql_env.py download   # -> data/spider_data/ (gitignored)
.venv/bin/python sql_env.py examples   # print 5 example prompts
```

Downloaded zip SHA-256 (2026-09-24):
`00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b`

| Split | Files | Examples | Databases |
|---|---|---|---|
| train | `train_spider.json` + `train_others.json` | 8,659 | 146 |
| dev (held-out test set) | `dev.json` | 1,034 | 20 |

Dev and train share no databases. **Dev is never used for training or tuning.**
The zip also contains the official Spider test split (2,147 examples, 206 DBs),
which we don't use.

## Prompt format

System prompt asks for a single SQLite query inside a ` ```sql ` block.
User message = `CREATE TABLE` statements read from the SQLite file (comments
stripped) + the question. Prompt length with the Qwen chat template:
median 419 tokens (train) / 302 (dev), max 1,838 / 928.

## Reward (`sql_env.score`)

- SQL = last ` ```sql ` block (fallbacks: any code block, raw `SELECT`/`WITH`).
- Executed read-only (`mode=ro`) plus an authorizer that only allows SELECT/READ/FUNCTION,
  so writes, `ATTACH` and `PRAGMA` are rejected. 5 s timeout via progress handler.
- Match = same rows as the gold result (multiset; ordered only if gold has `ORDER BY`;
  column order matters; floats rounded to 6 decimals).
- Reward 1.0 if correct, otherwise 0.0; optional `format_bonus` (e.g. 0.1) for a
  ` ```sql ` block that executes but is wrong.

```bash
.venv/bin/python test_sql_env.py   # unit tests
.venv/bin/python sql_env.py check  # all gold queries + reward-hacking probes -> results/phase2_env_check.json
```

**Validation split (`load_val`, 231 examples).** 10 train databases (seed 0, at most 25
questions each) are held out of training. All tuning decisions use this split
(`evaluate.py --split val`); dev is reserved for the final comparison.

**RL training set (`load_rl_train`, 6,076 examples after removing the validation DBs).** 7 train DBs (geo, scholar,
academic, restaurants, imdb, music_2, yelp) contain no rows, and 1,616 train gold
queries return an empty result, so a trivial `SELECT 1 WHERE 0` would score on
18.7% of raw train. These examples plus 3 broken gold queries are dropped for RL.
Dev stays unchanged. Its 49 empty-gold examples (4.7%) remain a known
false-positive source for execution accuracy.

## Evaluation (`evaluate.py`)

Greedy decoding, max 256 new tokens, one request at a time (latency = prefill + generation).

```bash
.venv/bin/python evaluate.py --n 200   # fixed random dev subset (seed 0)
.venv/bin/python evaluate.py           # full dev -> results/baseline_<model>.json
```

| Model | Dev n | Exec. accuracy | excl. empty gold | Mean latency | Peak memory |
|---|---|---|---|---|---|
| Qwen2.5-Coder-0.5B-Instruct (base) | 1,034 | 45.3% | 45.0% | 0.60 s | 1.5 GB |

Apple M4, 24 GB, MLX 0.32.2 / mlx-lm 0.31.3, bf16 weights.

### Large API model baseline (Claude)

`--api-model` sends the same system prompt and user message to a Claude model through the
official Anthropic SDK (`anthropic` 1.8.0) and records tokens, latency and cost per request.
Default `claude-opus-5`, effort `high` (the API default); current Claude models do not accept
`temperature`, so sampling stays at the API default. Server-side refusal fallbacks are enabled
(`fallbacks="default"`); `served_by` in the results shows which model answered.
Prices are hard-coded in `evaluate.API_PRICES` (Anthropic first-party rates; check the live
pricing page before quoting).

```bash
.venv/bin/python evaluate.py --api-model claude-opus-5 --split val --dry-run   # prints the request, no call
export ANTHROPIC_API_KEY=...                                                   # or: ant auth login
.venv/bin/python evaluate.py --api-model claude-opus-5 --split val --tag api   # 231 requests, costs money
.venv/bin/python evaluate.py --api-model claude-opus-5 --tag api               # dev: final comparison only
```

For a cheaper large-scale run without latency measurement, the Message Batches API costs half.
Prompt caching is not used: on Claude Opus 5 only prefixes of at least 512 tokens cache, which
only the longer schemas reach, and it would need the schema in its own content block. Since each
dev database is asked about ~50 times, caching the long schemas could lower cost in production.

## Local GRPO smoke test (`train_local.py`)

mlx-lm has no GRPO; we use the `train_grpo` Python API of the community package
[mlx-lm-lora](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora) (pinned 3.1.3) with our own
reward from `sql_env.py`. LoRA on all linear layers, no reference model by default (`--beta 0`).

```bash
.venv/bin/python train_local.py                    # 200 train questions x 8 answers, 300 steps, ~70 min
.venv/bin/python train_local.py --reward format    # reward variants: binary | format | length | length_correct
.venv/bin/python evaluate.py --split val --adapter checkpoints/grpo_local_binary --tag grpo_local_binary
```

Defaults: LoRA rank 8 / scale 20 on all linear layers, lr 1e-6, KL beta 0.04, temperature 0.8,
max 256 new tokens. Results (validation split, 231 questions on 10 unseen databases):

| Run | Setting | Trend on train questions per 100 steps | Validation |
|---|---|---|---|
| base model | – | – | 49.4% |
| 1 | library loss, lr 1e-5, 4 answers | -5.7 points (t = -3.6) | 24.2%\* |
| 3 | fixed loss, lr 1e-5, 4 answers | +1.5 points (t = 1.1) | 37.2%\* |
| 4 | fixed loss, lr 1e-6, KL 0.04, 8 answers | +5.8 points (t = 8.8) | **56.7%** |

\* trained before the validation split existed; 23 / 29 of their 200 training questions come from
validation DBs, so these values are, if anything, too optimistic. Run 2 ran out of memory.
Run 4 vs. base on validation: 24 questions only run 4 solves, 7 only the base model (McNemar z = 3.05).

Outputs: `checkpoints/<run>/` (LoRA adapter), `results/<run>.json` (per-step log incl. one sample
answer per step for spot checks), `results/<run>_reward.png`.

Reward variants (`sql_env.shaped_reward`, cf. the grid-world reward-engineering lecture), each
trained with the run-4 setting on the same 200 questions in the same order:

| Variant | Reward | Validation | vs. base (McNemar z) | Tokens | ` ```sql ` block |
|---|---|---|---|---|---|
| base model | – | 49.4% | – | 32.8 | 100% |
| `binary` | 1 if correct, else 0 | 56.7% | +3.05 | 29.9 | 100% |
| `format` | + 0.1 for a wrong but executable ` ```sql ` block | 56.3% | +2.83 | 29.5 | 100% |
| `length_correct` | correct: 1 - 0.0002 per char (max 0.2); else 0 | 55.8% | +2.69 | 20.5 | 0% |
| `length` | binary - 0.0002 per char (max 0.2) on every answer | **0.0%** | collapsed | 1.0 | 0% |

The three working variants do not differ significantly from each other (|z| < 0.5).
`length` is reward-hacked: an empty answer (0) beats every wrong answer (< 0), group-std
normalization turns those tiny differences into full advantages, and from step 130 the model
answered everything with an empty string. `length_correct` closes that loophole but saves
characters by dropping the ` ```sql ` fences (still scored correct via the raw-SQL fallback).
`format` lowers the share of groups without learning signal from 68% to 45% at the same end result.
Figure: `results/reward_variants_comparison.png`. The collapsed run crashed at step ~210 on a
logging bug that is fixed now; its 10-step curve and step-200 evaluation are in
`results/grpo_local_length_lr1e-6_g8_kl_collapsed.json`.

Known issues in mlx-lm-lora 3.1.3 and how `train_local.py` handles them:

- **Bug: the built-in GRPO loss ignores the prompt.** `grpo_loss` computes the completion
  log-probs from the completion tokens alone, without schema and question, and never scores
  the first completion token. It reinforces SQL text regardless of the question; our first
  run degraded (accuracy trend -5.7 points per 100 steps, t = -3.6). `make_grpo_loss` passes
  a prompt-conditioned loss via `train_grpo(loss_fn=...)`. It matches a plain forward pass up
  to bf16 rounding and also trains the end-of-answer token.
- The reward function is called twice per step with identical inputs; `SQLReward` caches the
  second call.
- Each step draws a random batch with replacement (a new shuffled iterator per step), so
  there are no clean epochs.
- Scoring prompt + answer with gradients costs memory: prompts are capped at 1,024 tokens
  (dev max is 928) and gradient checkpointing is on by default.

## Presentation (`praesentation/`)

`rl-text2sql_Gesamtvideo.mp4` (4:34, 1080p, no sound, the speaker talks over it) covers the whole
project in one film: problem, Part 1 (GRPO), reward hacking, Part 2 (case study, 7-of-9 rule),
Part 3 (the MDP, a step-by-step demo of the agent, learning curves, results, risk appetite, the
limit on the case study). `film.html` is the same film rendered live in the browser: space pauses,
arrow keys jump between chapters, F for full screen, P opens a speaker view in a second window
(the script for the current moment, seconds left for it, what comes next; it can also pause and
jump the film).

Earlier version of the talk:
`vortrag.html` is the 5-minute talk: five video tiles (why it matters, how GRPO learns, the
dashboard concept, results, reward hacking), rendered live in the browser — open the file,
click a tile, arrow keys switch videos. `demo.html` is the long-form interactive version for
questions afterwards. The `*.mp4` files are 1080p fallbacks of the five videos (e.g. for
PowerPoint). Everything works offline; all numbers come from `results/`.

## Part 2: from benchmark to a usable tool

Spider measures whether the model can write SQL. It does not measure whether a business
department could rely on it. Part 2 adds three things (German write-up: `BERICHT.md`, section 13).

### Case study database (`insurance_db.py`, `insurance_questions.json`)

A synthetic but realistic database of the fictional "Muster Versicherung AG" (15 tables, ~40,000
rows, fixed seed): legacy column names (`VTR_STAT_CD`, `JPRAEMIE`), a generic code table, status
codes, NULLs, a claims system that only starts in 2021, loss ratios around 0.65. The 59 test
questions are written like a business user would ask them: 50 German, 5 French, 4 Italian, three
difficulty levels, and 6 questions the database **cannot** answer (the right reaction is "I don't
know"). The model never trains on this database.

```bash
.venv/bin/python insurance_db.py build    # -> data/versicherung.sqlite
.venv/bin/python insurance_db.py check    # all gold queries run and return a result
.venv/bin/python insurance_db.py schema   # prompt schema incl. data catalogue + glossary
```

`--catalog` puts the data steward's column descriptions and a business glossary
("Schadenquote", "offener Schaden", "Stichtag") into the prompt, so we can measure how much
documented metadata is worth.

### Reliability layer (`reliable.py`)

Retry with the SQLite error (or an empty result) as feedback, self-consistency over `--samples`
answers grouped by their execution result, and abstention below a confidence threshold. Empty
results, NULL-only results and a single 0 get no vote: many different wrong filters agree on
"0" and would otherwise look confident. One run reports all strategies, pass@k and the
coverage/accuracy table for every threshold.

```bash
.venv/bin/python reliable.py --split versicherung --catalog --adapter checkpoints/grpo_local_binary_lr1e-6_g8_kl --tag rl
.venv/bin/python reliable.py --split versicherung --catalog --tag base
.venv/bin/python reliable.py --split val --n 100 --adapter checkpoints/grpo_local_binary_lr1e-6_g8_kl --tag rl
.venv/bin/python reliable.py --backend hf --model checkpoints/cloud_.../merged --split versicherung --catalog --tag cloud
```

### Prototype (`app.py`)

Local web app (standard library only plus the model backend): question in, SQL + result +
confidence out, "unsure" below the threshold, other model answers on request, editable SQL,
confirm / correct / reject. Every question goes to `logs/audit.jsonl`; confirmed and corrected
queries go to `logs/feedback.jsonl` as verified (question, SQL) pairs for the next RL round.

```bash
.venv/bin/python app.py --adapter checkpoints/grpo_local_binary_lr1e-6_g8_kl   # http://127.0.0.1:8000
```

## Part 3: an agent that learns when to trust the model (`rl_agent.py`)

Parts 1 and 2 are, in RL terms, a contextual bandit (one question, one action, immediate reward)
plus a hand-set rule ("answer if 7 of 9 samples agree"). Part 3 turns the decision itself into a
sequential MDP and lets an agent learn it from experience.

| | |
|---|---|
| Episode | one business question |
| Actions | `frage_modell` (one more SQL answer from the model), `lade_profil` (put a data profile into the prompt: sample rows, valid codes, for the case study also the data catalogue), `antworte` (return the largest group of equal results, ends), `gib_ab` (hand over to a person, ends) |
| State | answers so far, size of the largest and second-largest group of equal results, share of errors and empty results, profile loaded, steps used. Tabular agents use a small discretised version |
| Reward | correct +1, wrong −2, hand-over −0.3, every model call −0.02, profile −0.03, an unanswerable question answered counts as wrong. All values are flags (`--cost-wrong 4`) |
| Action mask | ask only while answers are left, profile once, answer only after at least one answer |

The language model is expensive and the agent needs tens of thousands of episodes, so `cache`
generates every answer once (1 greedy + 8 samples, without and with the profile), executes it
and stores result fingerprint and correctness. The Gymnasium environment then replays these
answers in random order. The agent never sees correctness, only what a live system would see.

Agents, all on the same environment: tabular Q-learning and Double Q-learning (ε-greedy,
optimistic initial values), Monte-Carlo control, model-based RL (count transitions and rewards,
then value iteration, in rounds), and DQN / Double DQN in plain numpy (experience replay, target
network, Huber loss, Adam). Baselines: always answer the
greedy SQL (Part 1), the 7-of-9 rule (Part 2), always hand over, random. The agent trains on the
validation questions and half of the Spider dev databases and is evaluated on the other half
(databases it never saw) and on the insurance case study.

```bash
# on the Mac, once (resumable; Ctrl+C and restart continues where it stopped)
.venv/bin/python rl_agent.py cache --split versicherung --adapter checkpoints/grpo_full_binary_b
.venv/bin/python rl_agent.py cache --split val --adapter checkpoints/grpo_full_binary_b
.venv/bin/python rl_agent.py cache --split dev --adapter checkpoints/grpo_full_binary_b
# anywhere, CPU only, minutes
.venv/bin/python rl_agent.py train --seeds 3                # table, learning curves, policy map
.venv/bin/python rl_agent.py sweep --agent modellbasiert    # vary the cost of errors and hand-overs
.venv/bin/python rl_agent.py transfer --agent double_q      # case study: k-fold with in-domain experience
.venv/bin/python rl_agent.py demo --agent double_q --n 5    # episodes step by step
```

Outputs: `results/agent_results.json`, `agent_lernkurven.png`, `agent_policy.png`,
`agent_sweep_*.{json,png}`, `agent_transfer_*.json`, `agent_demo_*.json`.

Result on 271 questions from 10 Spider databases the agent never saw (reward per question, mean
over 3 seeds): fixed 7-of-9 rule +0.205 with 9 model calls; learned agents +0.24 to +0.29 with
1 to 6 calls (Monte-Carlo +0.294, Double DQN +0.285). On the insurance case study the model
itself is the bottleneck (5 % greedy correct); there only the Q-learning variants come close to
"always hand over". Details and discussion: `BERICHT.md`, section 14.

## Cloud GRPO training (`train_cloud.py`)

TRL's `GRPOTrainer` with the same reward, data split and defaults as local run 4
(lr 1e-6 constant, KL beta 0.04, 8 answers per question, temperature 0.8, top-p 0.95, top-k 20,
LoRA rank 8 on all linear layers with `lora_alpha = 20 * rank`, TRL loss `dapo` = mean over all
answer tokens like the local loss). Both setups have exactly 4,399,104 trainable LoRA parameters.
Differences to the local run: 8 questions per optimizer step instead of 2, and one epoch
over all ~6,000 training questions instead of 200 questions.

Checked on the Mac without training (`--dry-run` builds data, reward, config and the full
trainer, grades 16 gold answers: all 1.00). Not yet run on a GPU.

### Run on a rented GPU

Any single NVIDIA GPU with at least 24 GB (e.g. RTX 4090, L4, A10G, L40S, A100, H100) is enough
for the 0.5B model; for 1.5B on 24 GB add `--grad-accum 2`.

```bash
# on the GPU machine (Linux + CUDA), with this repo copied or cloned
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-cloud.txt          # add wandb / vllm if needed
python sql_env.py download                     # Spider + SQLite databases (~206 MB)
python test_sql_env.py                         # reward sanity check, ~10 s
python train_cloud.py --dry-run                # everything except training
python train_cloud.py --max-steps 20           # short run: measure time per step first
tmux new -s grpo 'python train_cloud.py 2>&1 | tee train.log'   # full run: one epoch, 0.5B
# 1.5B, W&B logging, fast generation:
#   wandb login && python train_cloud.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --lora-rank 16 --wandb --use-vllm
```

CLI (see `--help`): `--model`, `--num-generations`, `--lr`, `--max-steps`, `--lora-rank`,
`--beta`, `--reward {binary,format,length}`, `--prompts-per-step`, `--grad-accum`, `--wandb`, `--use-vllm`.

### Bring results back and evaluate on the Mac

```bash
rsync -av gpu:rl-text2sql/checkpoints/cloud_Qwen2.5-Coder-0.5B-Instruct_binary/{merged,steps.json,log_history.json} \
      checkpoints/cloud_Qwen2.5-Coder-0.5B-Instruct_binary/
.venv/bin/python evaluate.py --model checkpoints/cloud_Qwen2.5-Coder-0.5B-Instruct_binary/merged --split val --tag cloud
.venv/bin/python train_local.py --plot checkpoints/cloud_Qwen2.5-Coder-0.5B-Instruct_binary/steps.json
```

`merged/` is a normal Hugging Face model (LoRA merged in), which mlx-lm loads directly.
Note the GPU's hourly price and the run time from `steps.json`; both are needed for the
cost comparison. Evaluate on `dev` only for the final comparison.
