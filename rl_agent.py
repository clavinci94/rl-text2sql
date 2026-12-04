"""Teil 3: Ein RL-Agent lernt, wann er dem Sprachmodell trauen kann.

Teil 1 trainierte das Sprachmodell (Policy Gradient, GRPO). Fachlich war das ein Contextual
Bandit: eine Frage, eine Aktion, sofort ein Reward. Teil 2 legte von Hand fest, wann das
System antwortet ("mindestens 7 von 9 Antworten stimmen ueberein"). Teil 3 macht daraus ein
echtes MDP mit Entscheidungsfolgen und verzoegertem Reward: Ein Agent steuert das
Sprachmodell Schritt fuer Schritt und lernt selbst, wann sich weiteres Nachforschen lohnt.

  Episode   eine Fachfrage an eine Datenbank
  Aktionen  0 frage_modell  eine weitere SQL-Antwort vom Sprachmodell holen
            1 lade_profil   Datenprofil in den Prompt laden (Beispielzeilen, gueltige Codes,
                            bei der Versicherung zusaetzlich der Datenkatalog); danach kommen
                            die Antworten aus dem reicheren Prompt
            2 antworte      die groesste Gruppe gleicher Resultate ausgeben (Ende)
            3 gib_ab        an einen Menschen uebergeben (Ende)
  Zustand   Anzahl Antworten, Einigkeit (groesste und zweitgroesste Gruppe), Fehlerquote,
            leere Resultate, Profil geladen, verbrauchte Schritte
  Reward    Kostenmodell: richtig +1, falsch -2, abgeben -0.3, je Modellaufruf -0.02,
            Profil -0.03 (alle Werte per Argument aenderbar: Risikoappetit als Stellschraube)

Das Sprachmodell ist teuer, der Agent braucht aber zehntausende Episoden. Darum erzeugt
`cache` EINMAL pro Frage alle Antworten (je 1 greedy + 8 gesampelt, mit und ohne Profil),
fuehrt sie aus und speichert Resultat-Fingerabdruck und Korrektheit. Die Umgebung spielt
diese Antworten dann in zufaelliger Reihenfolge ab: dieselbe Verteilung wie live, aber in
Millisekunden. Das ist Experience aus einem festen Generator, kein Schummeln: der Agent sieht
nie, ob eine Antwort korrekt ist, nur was ein echtes System sehen wuerde.

Verfahren (alle aus dem Kurs, alle auf derselben Umgebung):
  Baselines  immer greedy antworten, feste Regel aus Teil 2 (7 von 9), zufaellig, immer abgeben
  qlearning  tabellarisches Q-Learning, epsilon-greedy mit Abklingen (Woche 6/7)
  montecarlo Monte-Carlo-Control, lernt erst am Episodenende (Woche 3/4)
  modell     modellbasiert: Uebergaenge und Rewards zaehlen, dann Value Iteration (Woche 6/11)
  dqn        Deep Q-Network in numpy mit Experience Replay und Target Network (Woche 9)

    python rl_agent.py cache --split versicherung --adapter checkpoints/grpo_full_binary_b
    python rl_agent.py cache --split val --adapter checkpoints/grpo_full_binary_b
    python rl_agent.py cache --split dev --adapter checkpoints/grpo_full_binary_b
    python rl_agent.py train                 # alle Agenten, Auswertung, Grafiken
    python rl_agent.py sweep                 # Kostenmodell variieren (Business-Stellschraube)
    python rl_agent.py demo --n 3            # Episoden Schritt fuer Schritt ausgeben

Trennung: Der Agent trainiert auf den Validierungsfragen und der Haelfte der Test-
Datenbanken; ausgewertet wird auf der anderen Haelfte (Datenbanken, die der Agent nie sah)
und auf der Versicherungs-Fallstudie (andere Sprache, anderes Schema).
"""
import argparse
import json
import math
import random
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from sql_env import ROOT, SYSTEM_PROMPT, db_path, get_schema, load_split, load_val

import os
RESULTS = ROOT / "results"
CACHE_DIR = Path(os.environ.get("AGENT_CACHE_DIR", RESULTS))
CACHE = "agent_cache_{split}.jsonl"
ACTIONS = ["frage_modell", "lade_profil", "antworte", "gib_ab"]
ASK, PROFILE, ANSWER, ESCALATE = range(4)
COSTS = {"correct": 1.0, "wrong": 2.0, "escalate": 0.3, "ask": 0.02, "profile": 0.03}
MAX_STEPS = 12
DEV_PER_DB = 30          # dev questions per database in the cache (all 20 databases, about 530)
SAMPLES = 8              # per prompt: 1 greedy + 8 samples, as in Teil 2


# ---------------------------------------------------------------- data profile (action 1)

def data_profile(db_id, sample_rows=2, max_codes=8, max_len=24):
    """What an analyst looks at before writing a query: two example rows per table (small code
    tables in full) and, for text columns with few distinct short values, the valid codes."""
    con = sqlite3.connect(f"file:{db_path(db_id)}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", "replace")
    out = ["-- Datenprofil"]
    tables = [t for (t,) in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    for t in tables:
        cols = con.execute(f'PRAGMA table_info("{t}")').fetchall()
        try:
            n_rows = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            lookup = len(cols) <= 4 and n_rows <= 40          # code/lookup table: show it whole
            rows = con.execute(f'SELECT * FROM "{t}" LIMIT {n_rows if lookup else sample_rows}').fetchall()
        except sqlite3.Error:
            continue
        short = lambda v: (str(v)[:max_len] + "...") if isinstance(v, str) and len(v) > max_len else v
        if rows:
            out.append(f"-- {t}: " + "; ".join("(" + ", ".join(repr(short(v)) for v in r) + ")" for r in rows))
        for c in cols:
            name, ctype = c[1], (c[2] or "").upper()
            if "CHAR" not in ctype and "TEXT" not in ctype and ctype not in ("", "VARCHAR"):
                continue
            try:
                vals = con.execute(f'SELECT DISTINCT "{name}" FROM "{t}" WHERE "{name}" IS NOT NULL '
                                   f'LIMIT {max_codes + 1}').fetchall()
            except sqlite3.Error:
                continue
            vals = [v for (v,) in vals]
            if 1 < len(vals) <= max_codes and all(isinstance(v, str) and len(v) <= max_len for v in vals):
                out.append(f"--   {t}.{name}: " + ", ".join(repr(v) for v in sorted(vals)))
    con.close()
    return "\n".join(out)


def prompts(example):
    """(plain, rich) chat messages for one question."""
    db = example["db_id"]
    if db == "versicherung":
        from insurance_db import prompt_schema
        plain, rich = prompt_schema(False), prompt_schema(True) + "\n\n" + data_profile(db)
    else:
        plain = get_schema(db)
        rich = plain + "\n\n" + data_profile(db)
    msg = lambda schema: [{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": f"Database schema:\n{schema}\n\nQuestion: {example['question']}"}]
    return msg(plain), msg(rich)


# ---------------------------------------------------------------- cache (runs the language model once)

def load_cache_split(split):
    if split == "versicherung":
        from insurance_db import load_questions
        exs = load_questions()
        return [dict(ex, id=f"vers-{ex['id']}") for ex in exs]
    if split == "val":
        return [dict(ex, id=f"val-{i}") for i, ex in enumerate(load_val())]
    if split == "dev":
        by_db = defaultdict(list)
        for i, ex in enumerate(load_split("dev")):
            by_db[ex["db_id"]].append(dict(ex, id=f"dev-{i}"))
        out = []
        for db in sorted(by_db):
            out += random.Random(0).sample(by_db[db], min(DEV_PER_DB, len(by_db[db])))
        return out
    raise SystemExit(f"unknown split {split}")


def cache(args):
    """Resumable: questions already in the file are skipped, so Ctrl+C and restart is fine."""
    import reliable as R
    path = CACHE_DIR / CACHE.format(split=args.split)
    done = set()
    if path.exists():
        done = {json.loads(line)["id"] for line in path.open()}
    todo = [ex for ex in load_cache_split(args.split) if ex["id"] not in done]
    if args.n:
        todo = todo[:args.n]
    print(f"{args.split}: {len(done)} already cached, {len(todo)} to go")
    if not todo:
        return
    gen = R.make_generator(args.backend, args.model, args.adapter, seed=args.seed)
    t_start = time.time()
    with path.open("a") as f:
        for i, ex in enumerate(todo, 1):
            t0 = time.perf_counter()
            pools = {}
            for name, msgs in zip(("plain", "rich"), prompts(ex)):
                outs = gen(msgs, 1, 0.0) + gen(msgs, args.samples, R.SAMPLE_TEMPERATURE)
                cands = []
                for k, completion in enumerate(outs):
                    c = R.run_candidate(ex["db_id"], completion)
                    cands.append({"stage": "greedy" if k == 0 else "sample", "sql": c["sql"],
                                  "error": c["error"], "key": c["key"], "degenerate": c["degenerate"],
                                  "correct": bool(ex["query"]) and R.is_correct(ex, c)})
                pools[name] = cands
            rec = {"id": ex["id"], "split": args.split, "db_id": ex["db_id"], "question": ex["question"],
                   "unanswerable": ex["query"] is None, "level": ex.get("level"), "lang": ex.get("lang", "en"),
                   "pools": pools, "seconds": round(time.perf_counter() - t0, 2)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            eta = (time.time() - t_start) / i * (len(todo) - i) / 60
            ok = lambda p: sum(c["correct"] for c in pools[p])
            print(f"[{i}/{len(todo)}] richtig ohne Profil {ok('plain')}/{len(outs)}, mit Profil {ok('rich')}/{len(outs)} | {rec['seconds']:.0f}s | "
                  f"noch ~{eta:.0f} min | {ex['question'][:60]}", flush=True)
    print("written:", path)


def load_records(splits=("versicherung", "val", "dev")):
    recs = []
    for s in splits:
        p = CACHE_DIR / CACHE.format(split=s)
        if p.exists():
            recs += [json.loads(line) for line in p.open()]
    return recs


def split_records(recs, seed=0):
    """Agent train / test. Test = half of the dev databases (unseen by the agent) + the case study."""
    held = "dev" if any(r["split"] == "dev" for r in recs) else "val"   # val-only: development runs
    dbs = sorted({r["db_id"] for r in recs if r["split"] == held})
    random.Random(seed).shuffle(dbs)
    test_dbs = set(dbs[: len(dbs) // 2])
    train = [r for r in recs if r["split"] in ("val", "dev") and not (r["split"] == held and r["db_id"] in test_dbs)]
    test_spider = [r for r in recs if r["split"] == held and r["db_id"] in test_dbs]
    test_vers = [r for r in recs if r["split"] == "versicherung"]
    return train, {"spider_neu": test_spider, "versicherung": test_vers}


# ---------------------------------------------------------------- the environment

try:
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except ImportError:  # the environment also runs without gymnasium installed
    gym = spaces = None
    _Base = object


class SQLAgentEnv(_Base):
    """Gymnasium environment over cached language-model answers. One episode = one question."""
    metadata = {"render_modes": ["ansi"]}
    N_OBS = 10

    def __init__(self, records, costs=None, max_steps=MAX_STEPS, seed=0):
        self.records, self.costs, self.max_steps = records, dict(COSTS, **(costs or {})), max_steps
        self.rng = random.Random(seed)
        if spaces:
            self.action_space = spaces.Discrete(4)
            self.observation_space = spaces.Box(0.0, 1.0, (self.N_OBS,), dtype=np.float32)

    # -- episode bookkeeping
    def reset(self, seed=None, options=None):
        if _Base is not object:
            super().reset(seed=seed)
        if seed is not None:
            self.rng = random.Random(seed)
        idx = (options or {}).get("index")
        self.rec = self.records[idx] if idx is not None else self.rng.choice(self.records)
        self.queue = {}
        for name, pool in self.rec["pools"].items():  # greedy first, the samples in random order
            samples = pool[1:]
            self.rng.shuffle(samples)
            self.queue[name] = [pool[0]] + samples
        self.rich, self.drawn, self.steps, self.log = False, [], 0, []
        return self.obs(), self.info()

    def groups(self):
        return Counter(c["key"] for c in self.drawn if c["key"])

    def winner(self):
        """Largest group of equal results; tie -> the group seen first. None if nothing usable."""
        g = self.groups()
        if g:
            top = max(g.values())
            key = next(c["key"] for c in self.drawn if c["key"] and g[c["key"]] == top)
            return next(c for c in self.drawn if c["key"] == key)
        return next((c for c in self.drawn if not c["error"]), None)  # only empty/0 results left

    def obs(self):
        n = len(self.drawn)
        vals = sorted(self.groups().values(), reverse=True) + [0, 0]
        err = sum(1 for c in self.drawn if c["error"])
        deg = sum(1 for c in self.drawn if c["degenerate"])
        pool_left = len(self.queue["rich" if self.rich else "plain"]) - self.used(self.rich) > 0
        return np.array([float(self.rich), n / 18, vals[0] / 9, vals[1] / 9,
                         vals[0] / n if n else 0.0, err / n if n else 0.0, deg / n if n else 0.0,
                         self.steps / self.max_steps, float(vals[0] > 0), float(pool_left)], dtype=np.float32)

    def valid(self):
        """Action mask (Gymnasium style): ask only while the current pool has answers left, load the
        profile only once, answer only once there is at least one answer. Hand-over is always allowed."""
        pool = "rich" if self.rich else "plain"
        return np.array([self.used(self.rich) < len(self.queue[pool]), not self.rich, bool(self.drawn), True])

    def used(self, rich):
        return sum(1 for c in self.drawn if c.get("_pool") == ("rich" if rich else "plain"))

    def info(self):
        return {"question": self.rec["question"], "db_id": self.rec["db_id"]}

    def discrete(self):
        """Small table state for tabular methods: (profil, Antworten, groesste Gruppe, Einigkeit)."""
        n = len(self.drawn)
        top = max(self.groups().values(), default=0)
        nb = [0, 1, 2, 3, 3, 4, 4, 5, 5, 6][n] if n < 10 else 7   # 6 = all 9 answers of one prompt seen
        tb = min(top, 9)        # exact: "5 of 9 agree" and "9 of 9 agree" must be different states
        share = top / n if n else 0
        sb = 0 if share < 0.5 else 1 if share < 0.75 else 2
        return (int(self.rich), nb, tb, sb)

    def step(self, action):
        c = self.costs
        self.steps += 1
        reward, done, outcome = 0.0, False, None
        if action == ASK:
            pool = "rich" if self.rich else "plain"
            k = self.used(self.rich)
            if k < len(self.queue[pool]):
                self.drawn.append(dict(self.queue[pool][k], _pool=pool))
            reward = -c["ask"]
        elif action == PROFILE:
            reward = -c["profile"]
            self.rich = True
        elif action == ANSWER:
            w = self.winner()
            ok = (w is not None) and w["correct"] and not self.rec["unanswerable"]
            reward = c["correct"] if ok else -c["wrong"]
            done, outcome = True, "richtig" if ok else "falsch"
        elif action == ESCALATE:
            reward, done, outcome = -c["escalate"], True, "abgegeben"
        truncated = not done and self.steps >= self.max_steps
        if truncated:  # out of time: the question goes to a person anyway
            reward -= c["escalate"]
            outcome = "abgegeben"
        self.log.append((ACTIONS[action], round(reward, 3)))
        return self.obs(), reward, done, truncated, dict(self.info(), outcome=outcome, action_mask=self.valid())

    def render(self):
        g = self.groups()
        return (f"Profil={'ja' if self.rich else 'nein'} Antworten={len(self.drawn)} "
                f"Gruppen={sorted(g.values(), reverse=True)} Fehler={sum(1 for c in self.drawn if c['error'])}")


# ---------------------------------------------------------------- policies

class Policy:
    name = "policy"
    track_records, track_every, eval_curve = None, 1000, None

    def track(self, ep, costs=None, force=False):
        """Learning curve without exploration: every `track_every` episodes, play every training
        question once greedily and record the mean reward."""
        if self.track_records and (force or ep % self.track_every == 0):
            state = random.getstate()
            ev = evaluate(self, self.track_records, costs, repeats=1, seed=999, keep_questions=False)
            random.setstate(state)
            self.eval_curve = (self.eval_curve or []) + [(ep, ev["reward_mean"])]

    def act(self, env, obs, explore=False):
        raise NotImplementedError


class AlwaysGreedy(Policy):
    """What Teil 1 does: take the model's first answer."""
    name = "immer_antworten"

    def act(self, env, obs, explore=False):
        return ASK if not env.drawn else ANSWER


class Teil2Rule(Policy):
    """Teil 2: 9 answers, answer if at least 7 agree, else hand over."""
    name = "regel_7_von_9"

    def __init__(self, k=7, n=9):
        self.k, self.n = k, n

    def act(self, env, obs, explore=False):
        if len(env.drawn) < self.n:
            return ASK
        return ANSWER if max(env.groups().values(), default=0) >= self.k else ESCALATE


class AlwaysEscalate(Policy):
    name = "immer_abgeben"

    def act(self, env, obs, explore=False):
        return ESCALATE


class RandomPolicy(Policy):
    name = "zufall"

    def act(self, env, obs, explore=False):
        return int(random.choice(np.flatnonzero(env.valid())))


def eps_greedy(q, explore, eps, mask):
    valid = np.flatnonzero(mask)
    if explore and random.random() < eps:
        return int(random.choice(valid))
    qv = q[valid]
    return int(random.choice(valid[qv == qv.max()]))


def masked_max(q, mask):
    return float(q[mask].max())


class QLearning(Policy):
    """Tabular Q-learning (TD control). Q(s,a) <- Q(s,a) + alpha [r + gamma max Q(s',a') - Q(s,a)]."""
    name = "q_learning"

    def __init__(self, alpha=0.05, gamma=1.0, eps_start=1.0, eps_end=0.05, q_init=1.0):
        # optimistic start (Sutton & Barto 2.6): every action looks as good as a correct answer until
        # tried, so "hand over" (a safe -0.3) cannot freeze the agent before it has explored asking
        self.q_init = q_init
        self.Q = defaultdict(lambda: np.full(4, q_init))
        self.visits = Counter()
        self.alpha, self.gamma, self.eps_start, self.eps_end, self.eps = alpha, gamma, eps_start, eps_end, eps_start

    def act(self, env, obs, explore=False):
        return eps_greedy(self.Q[env.discrete()], explore, self.eps, env.valid())

    def train(self, env, episodes, log_every=500):
        curve = []
        for ep in range(episodes):
            self.eps = max(self.eps_end, self.eps_start - (self.eps_start - self.eps_end) * ep / (0.7 * episodes))
            self.track(ep, env.costs)
            obs, _ = env.reset()
            s, total, done = env.discrete(), 0.0, False
            while not done:
                a = self.act(env, obs, explore=True)
                obs, r, term, trunc, _ = env.step(a)
                s2, done, total = env.discrete(), term or trunc, total + r
                target = r if done else r + self.gamma * masked_max(self.Q[s2], env.valid())
                self.visits[s] += 1
                self.Q[s][a] += self.alpha * (target - self.Q[s][a])
                s = s2
            curve.append(total)
        return smooth(curve, log_every)


class DoubleQLearning(QLearning):
    """Double Q-learning (van Hasselt 2010). Plain Q-learning takes max over noisy estimates and so
    overestimates actions whose value it has only seen a few lucky times (maximization bias). Here
    two tables learn from separate halves of the experience: one picks the best next action, the
    other values it. The agent acts on their mean."""
    name = "double_q"

    def __init__(self, **kw):
        super().__init__(**kw)
        self.QA = defaultdict(lambda: np.full(4, self.q_init))
        self.QB = defaultdict(lambda: np.full(4, self.q_init))

    def train(self, env, episodes, log_every=500):
        curve = []
        for ep in range(episodes):
            self.eps = max(self.eps_end, self.eps_start - (self.eps_start - self.eps_end) * ep / (0.7 * episodes))
            self.track(ep, env.costs)
            obs, _ = env.reset()
            s, total, done = env.discrete(), 0.0, False
            while not done:
                a = self.act(env, obs, explore=True)
                obs, r, term, trunc, _ = env.step(a)
                s2, done, total = env.discrete(), term or trunc, total + r
                upd, other = (self.QA, self.QB) if random.random() < 0.5 else (self.QB, self.QA)
                if done:
                    target = r
                else:
                    mask = env.valid()
                    best = int(np.argmax(np.where(mask, upd[s2], -1e9)))   # chosen by one table ...
                    target = r + self.gamma * other[s2][best]                 # ... valued by the other
                upd[s][a] += self.alpha * (target - upd[s][a])
                self.Q[s] = (self.QA[s] + self.QB[s]) / 2
                self.visits[s] += 1
                s = s2
            curve.append(total)
        return smooth(curve, log_every)


class MonteCarlo(QLearning):
    """Every-visit Monte-Carlo control: waits for the end of the episode, then moves every visited
    Q(s,a) to the mean of the returns G observed after it (sample average, step size 1/N).
    No bootstrapping, so no bias, but high variance: one wrong answer (-2) weighs a lot."""
    name = "monte_carlo"

    def train(self, env, episodes, log_every=500):
        N, curve = Counter(), []
        for ep in range(episodes):
            self.eps = max(self.eps_end, self.eps_start - (self.eps_start - self.eps_end) * ep / (0.7 * episodes))
            self.track(ep, env.costs)
            obs, _ = env.reset()
            traj, done = [], False
            while not done:
                s = env.discrete()
                a = self.act(env, obs, explore=True)
                obs, r, term, trunc, _ = env.step(a)
                traj.append((s, a, r))
                done = term or trunc
            g = 0.0
            for s, a, r in reversed(traj):
                g = r + self.gamma * g
                N[(s, a)] += 1
                self.Q[s][a] += (g - self.Q[s][a]) / N[(s, a)]
            curve.append(sum(r for _, _, r in traj))
        return smooth(curve, log_every)


class ModelBased(QLearning):
    """Model-based RL: count transitions P(s'|s,a) and mean rewards R(s,a) from experience (the
    model is learned like a supervised problem), then plan with value iteration on that model.
    Several rounds: round 1 explores at random, later rounds act epsilon-greedily on the current
    plan, so the model gets sharper exactly where the agent actually goes."""
    name = "modellbasiert"

    def train(self, env, episodes, log_every=500, rounds=10, eps_plan=0.1):
        self.T, self.Rsum, self.N = defaultdict(Counter), defaultdict(float), Counter()
        curve = []
        per_round = episodes // rounds
        for rnd in range(rounds):
            self.eps = 1.0 if rnd == 0 else eps_plan
            for _ in range(per_round):
                obs, _ = env.reset()
                done, total = False, 0.0
                while not done:
                    s = env.discrete()
                    a = self.act(env, obs, explore=True)
                    obs, r, term, trunc, _ = env.step(a)
                    done = term or trunc
                    s2 = "END" if done else env.discrete()
                    self.T[(s, a)][s2] += 1
                    self.Rsum[(s, a)] += r
                    self.N[(s, a)] += 1
                    total += r
                curve.append(total)
            self.plan()
            self.track((rnd + 1) * per_round, env.costs, force=True)
        self.model_size = {"zustaende": len({s for (s, _a) in self.T}), "uebergaenge": sum(self.N.values())}
        return smooth(curve, log_every)

    def plan(self, sweeps=300, tol=1e-6):
        """Value iteration: V(s) = max_a [ R(s,a) + gamma * sum_s' P(s'|s,a) V(s') ]."""
        states = {s for (s, _a) in self.T}
        V = defaultdict(float)
        for _ in range(sweeps):
            delta = 0.0
            for s in states:
                qs = []
                for a in range(4):
                    n = self.N[(s, a)]
                    if n == 0:
                        qs.append(-1e9)   # never tried: no model, do not plan with it
                        continue
                    exp = sum(cnt * (0.0 if s2 == "END" else V[s2]) for s2, cnt in self.T[(s, a)].items()) / n
                    qs.append(self.Rsum[(s, a)] / n + self.gamma * exp)
                self.Q[s] = np.array(qs)
                delta = max(delta, abs(max(qs) - V[s]))
                V[s] = max(qs)
            if delta < tol:
                break


class DQN(Policy):
    """Deep Q-Network in numpy: MLP 10-64-64-4, experience replay, target network, Huber loss, Adam.
    Learns on the continuous observation instead of the hand-made table state."""
    name = "dqn"

    def __init__(self, hidden=64, lr=1e-3, gamma=1.0, batch=64, buffer=50_000, target_every=500,
                 eps_start=1.0, eps_end=0.05, seed=0, double=False):
        self.double = double
        self.name = "double_dqn" if double else "dqn"
        rng = np.random.default_rng(seed)
        sizes = [SQLAgentEnv.N_OBS, hidden, hidden, 4]
        self.W = [rng.normal(0, math.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.target = ([w.copy() for w in self.W], [b.copy() for b in self.b])
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0
        self.lr, self.gamma, self.batch, self.target_every = lr, gamma, batch, target_every
        self.buffer, self.cap, self.pos = [], buffer, 0
        self.eps_start, self.eps_end, self.eps = eps_start, eps_end, eps_start

    def forward(self, x, params=None):
        W, b = params or (self.W, self.b)
        acts = [x]
        for i in range(len(W)):
            x = x @ W[i] + b[i]
            if i < len(W) - 1:
                x = np.maximum(x, 0)
            acts.append(x)
        return x, acts

    def act(self, env, obs, explore=False):
        q, _ = self.forward(obs[None, :])
        return eps_greedy(q[0], explore, self.eps, env.valid())

    def learn(self):
        idx = np.random.randint(len(self.buffer), size=self.batch)
        s, a, r, s2, d, m2 = (np.array(x) for x in zip(*[self.buffer[i] for i in idx]))
        q_next, _ = self.forward(s2, self.target)
        if self.double:   # Double DQN: the online network picks the action, the target network values it
            q_online, _ = self.forward(s2)
            best = np.where(m2, q_online, -1e9).argmax(1)
            v_next = q_next[np.arange(self.batch), best]
        else:
            v_next = np.where(m2, q_next, -1e9).max(1)
        y = r + self.gamma * (1 - d) * v_next
        q, acts = self.forward(s)
        err = q[np.arange(self.batch), a] - y
        grad_q = np.zeros_like(q)
        grad_q[np.arange(self.batch), a] = np.clip(err, -1, 1) / self.batch   # Huber loss gradient
        grads_W, grads_b, g = [], [], grad_q
        for i in reversed(range(len(self.W))):
            grads_W.insert(0, acts[i].T @ g)
            grads_b.insert(0, g.sum(0))
            if i:
                g = (g @ self.W[i].T) * (acts[i] > 0)
        self.t += 1
        for j, (p, gr) in enumerate(zip(self.W + self.b, grads_W + grads_b)):  # Adam
            self.m[j] = 0.9 * self.m[j] + 0.1 * gr
            self.v[j] = 0.999 * self.v[j] + 0.001 * gr * gr
            mh, vh = self.m[j] / (1 - 0.9 ** self.t), self.v[j] / (1 - 0.999 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)
        if self.t % self.target_every == 0:
            self.target = ([w.copy() for w in self.W], [b.copy() for b in self.b])
        return float(np.mean(err ** 2))

    def train(self, env, episodes, log_every=500, warmup=1000):
        curve, steps = [], 0
        for ep in range(episodes):
            self.eps = max(self.eps_end, self.eps_start - (self.eps_start - self.eps_end) * ep / (0.7 * episodes))
            self.track(ep, env.costs)
            obs, _ = env.reset()
            total, done = 0.0, False
            while not done:
                a = self.act(env, obs, explore=True)
                obs2, r, term, trunc, _ = env.step(a)
                done = term or trunc
                item = (obs, a, r, obs2, float(done), env.valid())   # time-out ends with the hand-over cost
                if len(self.buffer) < self.cap:
                    self.buffer.append(item)
                else:
                    self.buffer[self.pos] = item
                self.pos = (self.pos + 1) % self.cap
                obs, total, steps = obs2, total + r, steps + 1
                if len(self.buffer) >= warmup:
                    self.learn()
            curve.append(total)
        return smooth(curve, log_every)


def smooth(curve, every):
    return [round(float(np.mean(curve[i:i + every])), 4) for i in range(0, len(curve), every)]


# ---------------------------------------------------------------- evaluation

def evaluate(policy, records, costs=None, repeats=5, seed=123, keep_questions=True):
    """Every question `repeats` times (different answer orders), no exploration."""
    env = SQLAgentEnv(records, costs, seed=seed)
    outcomes, rewards, asks, profiles, per_q = Counter(), [], [], [], []
    for rep in range(repeats):
        for i in range(len(records)):
            obs, _ = env.reset(seed=seed * 1000 + rep * 7919 + i, options={"index": i})
            done, total, info = False, 0.0, {}
            while not done:
                a = policy.act(env, obs, explore=False)
                obs, r, term, trunc, info = env.step(a)
                total += r
                done = term or trunc
            outcomes[info["outcome"]] += 1
            rewards.append(total)
            asks.append(sum(1 for name, _ in env.log if name == "frage_modell"))
            profiles.append(any(name == "lade_profil" for name, _ in env.log))
            if rep == 0 and keep_questions:
                per_q.append({"id": records[i]["id"], "outcome": info["outcome"], "steps": [n for n, _ in env.log]})
    n = sum(outcomes.values())
    answered = outcomes["richtig"] + outcomes["falsch"]
    return {"reward_mean": round(float(np.mean(rewards)), 4), "n_episodes": n,
            "richtig": round(outcomes["richtig"] / n, 4), "falsch": round(outcomes["falsch"] / n, 4),
            "abgegeben": round(outcomes["abgegeben"] / n, 4),
            "genauigkeit_beantwortet": round(outcomes["richtig"] / answered, 4) if answered else None,
            "modellaufrufe_mittel": round(float(np.mean(asks)), 2),
            "profil_genutzt": round(float(np.mean(profiles)), 4), "fragen": per_q}


def make_agents(seed):
    return [AlwaysGreedy(), Teil2Rule(), AlwaysEscalate(), RandomPolicy(),
            QLearning(), DoubleQLearning(), MonteCarlo(), ModelBased(), DQN(seed=seed), DQN(seed=seed, double=True)]


METRICS = ("reward_mean", "richtig", "falsch", "abgegeben", "genauigkeit_beantwortet", "modellaufrufe_mittel",
           "profil_genutzt")


def train_agents(train, tests, costs, episodes, seed, verbose=True):
    """One full run: every agent trained from scratch with this seed, evaluated on all splits."""
    random.seed(seed)
    np.random.seed(seed)
    env = SQLAgentEnv(train, costs, seed=seed)
    results, trained = {}, {}
    for agent in make_agents(seed):
        t0 = time.time()
        agent.track_records, agent.track_every = train, max(500, episodes // 30)
        curve = agent.train(env, episodes) if hasattr(agent, "train") else None
        if curve:
            agent.track(episodes, env.costs, force=True)
        res = {"train_seconds": round(time.time() - t0, 1), "curve": curve, "eval_curve": agent.eval_curve,
               "train": evaluate(agent, train, costs, keep_questions=False)}
        for name, recs_t in tests.items():
            if recs_t:
                res[name] = evaluate(agent, recs_t, costs)
        if hasattr(agent, "model_size"):
            res["model_size"] = agent.model_size
        results[agent.name], trained[agent.name] = res, agent
        if verbose:
            row = res.get("spider_neu") or res["train"]
            print(f"  {agent.name:16s} reward {row['reward_mean']:+.3f} | richtig {row['richtig']:.2f} "
                  f"falsch {row['falsch']:.2f} abgegeben {row['abgegeben']:.2f} | "
                  f"Aufrufe {row['modellaufrufe_mittel']:.1f} | {res['train_seconds']}s", flush=True)
    return results, trained


def run_train(args):
    recs = load_records()
    if not recs:
        raise SystemExit("no cache yet: run `python rl_agent.py cache --split ...` first")
    train, tests = split_records(recs)          # the data split is fixed, only training seeds vary
    print(f"train {len(train)} questions | " + " | ".join(f"{k} {len(v)}" for k, v in tests.items()))
    costs = dict(COSTS, **(args.costs or {}))
    seeds = list(range(args.seed, args.seed + args.seeds))
    out = {"costs": costs, "episodes": args.episodes, "seeds": seeds, "n_train": len(train),
           "n_test": {k: len(v) for k, v in tests.items()}, "runs": {}}
    first = None
    for seed in seeds:
        print(f"seed {seed}")
        results, trained = train_agents(train, tests, costs, args.episodes, seed)
        out["runs"][seed] = results
        if first is None:
            first = trained
    # mean and standard deviation over seeds, per agent and split
    summary = {}
    for name in out["runs"][seeds[0]]:
        summary[name] = {}
        for split in ["train"] + [k for k, v in tests.items() if v]:
            rows = [out["runs"][sd][name][split] for sd in seeds]
            summary[name][split] = {m: [round(float(np.mean([r[m] for r in rows if r[m] is not None] or [np.nan])), 4),
                                        round(float(np.std([r[m] for r in rows if r[m] is not None] or [np.nan])), 4)]
                                    for m in METRICS}
    out["summary"] = summary
    q = first["q_learning"].Q
    out["q_table_seed0"] = {str(s): [round(float(x), 3) for x in v] for s, v in sorted(q.items())}
    tag = f"_{args.tag}" if args.tag else ""
    path = RESULTS / f"agent_results{tag}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print_table(out)
    print("written:", path)
    plots(out, first, tag)
    return out, first


def print_table(out):
    splits = [s for s in ("train", "spider_neu", "versicherung") if s in next(iter(out["summary"].values()))]
    print(f"\nMittel ± Std über {len(out['seeds'])} Seeds (Reward pro Frage; richtig/falsch/abgegeben in %)")
    for name, res in out["summary"].items():
        cells = []
        for sp in splits:
            r = res[sp]
            cells.append(f"{sp} {r['reward_mean'][0]:+.3f}±{r['reward_mean'][1]:.3f} "
                         f"({100 * r['richtig'][0]:.0f}/{100 * r['falsch'][0]:.0f}/{100 * r['abgegeben'][0]:.0f}, "
                         f"{r['modellaufrufe_mittel'][0]:.1f} Aufr.)")
        print(f"{name:16s} " + " | ".join(cells))


SERIES = {"q_learning": "#86b6ef", "double_q": "#2a78d6", "monte_carlo": "#eb6834", "modellbasiert": "#1baf7a",
          "dqn": "#f2b8cf", "double_dqn": "#e87ba4"}
ACTION_COLORS = {ASK: "#2a78d6", PROFILE: "#eda100", ANSWER: "#008300", ESCALATE: "#e34948"}
ACTION_LABELS = {ASK: "fragen", PROFILE: "Profil", ANSWER: "antworten", ESCALATE: "abgeben"}


def plots(out, trained, tag=""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 8})
    fig, ax = plt.subplots(figsize=(8, 4), dpi=160)
    runs = list(out["runs"].values())
    for name in runs[0]:
        curves = [r[name]["eval_curve"] for r in runs if r[name].get("eval_curve")]
        if not curves:
            continue
        xs = [x for x, _ in curves[0]]
        ys = np.array([[y for _, y in c] for c in curves])
        mean = ys.mean(0)
        ax.fill_between(xs, ys.min(0), ys.max(0), color=SERIES.get(name), alpha=.12, lw=0)
        ax.plot(xs, mean, label=name, lw=2, color=SERIES.get(name), marker="o" if name == "modellbasiert" else None, ms=4)
    base = {n: out["summary"][n]["train"]["reward_mean"][0] for n in ("regel_7_von_9", "immer_antworten", "immer_abgeben")
            if n in out["summary"]}
    for i, (name, y) in enumerate(sorted(base.items(), key=lambda kv: -kv[1])):
        ax.axhline(y, ls=(0, (4, 3)), lw=1, color="#8a8a85")
        ax.annotate(name.replace("_", " "), (1.0, y), xycoords=("axes fraction", "data"), xytext=(4, -3 if i % 2 else 3),
                    textcoords="offset points", fontsize=7, color="#5f5e5a", va="center")
    ax.set_xlabel("Trainingsepisoden")
    ax.set_ylabel("Ø Reward pro Frage (ohne Exploration)")
    ax.set_title(f"Lernkurven (Mittel über {len(runs)} Seeds, Band = Min/Max)", loc="left", fontsize=9)
    ax.grid(axis="y", alpha=.25)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(rect=(0, 0, 0.88, 1))
    fig.savefig(RESULTS / f"agent_lernkurven{tag}.png")
    plt.close(fig)
    maps = [n for n in ("q_learning", "double_q") if n in trained]
    if maps:  # policy maps, like the arrows in the grid world
        records = trained[maps[0]].track_records
        fig, axes = plt.subplots(len(maps), 2, figsize=(9.5, 4.6 * len(maps)), dpi=160, squeeze=False)
        nlab = ["0", "1", "2", "3-4", "5-6", "7-8", "9", "10+"]
        for row, name in zip(axes, maps):
            cells = greedy_visits(trained[name], records)
            for ax, rich in zip(row, (0, 1)):
                for (r, nb, tb), acts in cells.items():
                    if r != rich or sum(acts.values()) < 10:
                        continue
                    a, cnt = acts.most_common(1)[0]
                    ax.add_patch(plt.Rectangle((nb + .03, tb + .03), .94, .94, color=ACTION_COLORS[a]))
                    ax.text(nb + .5, tb + .58, ACTION_LABELS[a], ha="center", va="center", fontsize=6.5, color="white")
                    ax.text(nb + .5, tb + .28, sum(acts.values()), ha="center", va="center", fontsize=5.5,
                            color="white", alpha=.85)
                ax.set_xlim(0, 8)
                ax.set_ylim(0, 10)
                ax.set_xticks([i + .5 for i in range(8)], nlab)
                ax.set_yticks([i + .5 for i in range(10)], [str(i) for i in range(10)])
                ax.tick_params(length=0)
                ax.set_xlabel("Antworten bisher")
                ax.set_ylabel("grösste Gruppe\ngleicher Resultate")
                ax.set_title(f"{name.replace('_', '-')}, {'mit' if rich else 'ohne'} Datenprofil", fontsize=9)
                for sp in ax.spines.values():
                    sp.set_visible(False)
        handles = [plt.Rectangle((0, 0), 1, 1, color=ACTION_COLORS[a]) for a in range(4)]
        fig.legend(handles, [ACTION_LABELS[a] for a in range(4)], loc="lower center", ncol=4, frameon=False, fontsize=8)
        fig.suptitle("Gelernte Policy: was der Agent in den Zuständen tut, die er wirklich erreicht "
                     "(kleine Zahl = Besuche)", fontsize=10)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(RESULTS / f"agent_policy{tag}.png")
        plt.close(fig)


def greedy_visits(agent, records, repeats=3):
    """(profile, answers bucket, largest group) -> Counter of actions, from greedy play on `records`."""
    env = SQLAgentEnv(records, seed=4242)
    cells = defaultdict(Counter)
    state = random.getstate()
    for rep in range(repeats):
        for i in range(len(records)):
            obs, _ = env.reset(seed=4242 + rep * 100_000 + i, options={"index": i})
            done = False
            while not done:
                rich, nb, tb, _sb = env.discrete()
                a = agent.act(env, obs)
                cells[(rich, nb, tb)][a] += 1
                obs, _r, term, trunc, _ = env.step(a)
                done = term or trunc
    random.setstate(state)
    return cells


AGENTS = {"q_learning": QLearning, "double_q": DoubleQLearning, "monte_carlo": MonteCarlo, "modellbasiert": ModelBased,
          "dqn": DQN}


def run_sweep(args):
    """The cost model is a business decision ("Risikoappetit"). Vary the price of a wrong answer and
    of a hand-over, retrain the agent from scratch each time, and show how its behaviour shifts."""
    train, tests = split_records(load_records())
    test = tests["spider_neu"] or train
    rows = []
    for wrong in (0.5, 1.0, 2.0, 4.0, 8.0):
        for esc in (0.1, 0.3, 0.6):
            costs = dict(COSTS, **(args.costs or {}), wrong=wrong, escalate=esc)
            random.seed(args.seed)
            np.random.seed(args.seed)
            agent = AGENTS[args.agent](seed=args.seed) if args.agent == "dqn" else AGENTS[args.agent]()
            agent.train(SQLAgentEnv(train, costs, seed=args.seed), args.episodes)
            ev = evaluate(agent, test, costs, keep_questions=False)
            rule = evaluate(Teil2Rule(), test, costs, keep_questions=False)
            rows.append({"falsch_kostet": wrong, "abgeben_kostet": esc, **{k: ev[k] for k in METRICS},
                         "regel_reward": rule["reward_mean"]})
            r = rows[-1]
            print(f"falsch -{wrong:<4} abgeben -{esc:<4} | richtig {r['richtig']:.2f} falsch {r['falsch']:.2f} "
                  f"abgegeben {r['abgegeben']:.2f} | Aufrufe {r['modellaufrufe_mittel']:.1f} | "
                  f"reward {r['reward_mean']:+.3f} (Regel {r['regel_reward']:+.3f})", flush=True)
    path = RESULTS / f"agent_sweep_{args.agent}.json"
    path.write_text(json.dumps(rows, indent=1))
    print("written:", path)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 8})
    fig, ax = plt.subplots(figsize=(6.5, 4), dpi=160)
    blues = {0.1: "#86b6ef", 0.3: "#2a78d6", 0.6: "#184f95"}
    for esc, color in blues.items():
        pts = [r for r in rows if r["abgeben_kostet"] == esc]
        ax.plot([100 * r["abgegeben"] for r in pts], [100 * r["falsch"] for r in pts], "-o", color=color, ms=5, lw=1.5,
                label=f"Abgabe kostet {esc}")
        for r in pts:
            ax.annotate(f"−{r['falsch_kostet']:g}", (100 * r["abgegeben"], 100 * r["falsch"]), xytext=(5, 3),
                        textcoords="offset points", fontsize=6.5, color="#5f5e5a")
    ax.set_xlabel("an Menschen abgegeben (%)")
    ax.set_ylabel("falsche Antworten (%)")
    ax.set_title("Risikoappetit: je teurer ein Fehler (Zahl am Punkt), desto vorsichtiger der Agent", loc="left", fontsize=9)
    ax.grid(alpha=.25)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / f"agent_sweep_{args.agent}.png")
    plt.close(fig)


def run_transfer(args, folds=5, weight=4):
    """Distribution shift: the case study is another language, another schema and a much weaker
    model (5 % greedy correct instead of 68 %). Does the agent adapt once it has some experience
    from this domain, e.g. from the prototype's feedback log? k-fold cross-validation over the 59
    case-study questions: train on Spider plus the other folds (repeated `weight` times so they
    are not drowned out), evaluate on the held-out fold. Every question is tested exactly once."""
    train, tests = split_records(load_records())
    vers = list(tests["versicherung"])
    random.Random(0).shuffle(vers)
    parts = [vers[i::folds] for i in range(folds)]
    seeds = list(range(args.seed, args.seed + args.seeds))
    rows = {}
    for variant in ("nur_spider", "mit_fallstudie"):
        evs = []
        for seed in seeds:
            for k in range(folds):
                extra = [r for j, p in enumerate(parts) if j != k for r in p] * weight if variant == "mit_fallstudie" else []
                random.seed(seed)
                np.random.seed(seed)
                agent = AGENTS[args.agent](seed=seed) if args.agent == "dqn" else AGENTS[args.agent]()
                agent.train(SQLAgentEnv(train + extra, args.costs, seed=seed), args.episodes)
                evs.append(evaluate(agent, parts[k], args.costs, keep_questions=False))
        n = sum(e["n_episodes"] for e in evs)
        rows[variant] = {m: round(sum(e[m] * e["n_episodes"] for e in evs) / n, 4)
                         for m in ("reward_mean", "richtig", "falsch", "abgegeben", "modellaufrufe_mittel", "profil_genutzt")}
        rows[variant]["reward_pro_seed"] = [round(float(np.mean([e["reward_mean"] for e in evs[i * folds:(i + 1) * folds]])), 4)
                                            for i in range(len(seeds))]
        print(variant, rows[variant], flush=True)
    for base in (AlwaysEscalate(), Teil2Rule(), AlwaysGreedy()):
        ev = evaluate(base, vers, args.costs, keep_questions=False)
        rows[base.name] = {m: ev[m] for m in ("reward_mean", "richtig", "falsch", "abgegeben", "modellaufrufe_mittel")}
        print(base.name, rows[base.name])
    path = RESULTS / f"agent_transfer_{args.agent}.json"
    path.write_text(json.dumps({"agent": args.agent, "folds": folds, "weight": weight, "seeds": seeds,
                                "episodes": args.episodes, "results": rows}, indent=1))
    print("written:", path)


def run_demo(args):
    """Train one agent, then print (and save) episodes on the case study step by step."""
    train, tests = split_records(load_records())
    random.seed(args.seed)
    np.random.seed(args.seed)
    agent = AGENTS[args.agent](seed=args.seed) if args.agent == "dqn" else AGENTS[args.agent]()
    agent.train(SQLAgentEnv(train, args.costs, seed=args.seed), args.episodes)
    recs = tests["versicherung"] or tests["spider_neu"]
    env = SQLAgentEnv(recs, args.costs, seed=7)
    traces = []
    for i in range(min(args.n or 5, len(recs))):
        obs, info = env.reset(options={"index": i})
        print("\nFrage:", info["question"])
        done, steps = False, []
        while not done:
            a = agent.act(env, obs)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
            steps.append({"aktion": ACTIONS[a], "reward": round(r, 3), "zustand": env.render()})
            print(f"  {ACTIONS[a]:13s} reward {r:+.2f} | {env.render()}")
        w = env.winner()
        print("  Ergebnis:", info["outcome"])
        traces.append({"frage": info["question"], "unbeantwortbar": env.rec["unanswerable"], "schritte": steps,
                       "ergebnis": info["outcome"], "sql": w["sql"] if w and info["outcome"] != "abgegeben" else None})
    path = RESULTS / f"agent_demo_{args.agent}.json"
    path.write_text(json.dumps(traces, indent=1, ensure_ascii=False))
    print("written:", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["cache", "train", "sweep", "demo", "transfer"])
    ap.add_argument("--split", choices=["versicherung", "val", "dev"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--backend", default="mlx", choices=["mlx", "hf"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--samples", type=int, default=SAMPLES, help="cache: sampled answers per prompt (plus 1 greedy)")
    ap.add_argument("--episodes", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=3, help="number of training seeds (train)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--agent", default="double_q", choices=["q_learning", "double_q", "monte_carlo", "modellbasiert", "dqn"])
    for k in COSTS:
        ap.add_argument(f"--cost-{k}", type=float, default=None)
    args = ap.parse_args()
    args.costs = {k: getattr(args, f"cost_{k}") for k in COSTS if getattr(args, f"cost_{k}") is not None}
    if args.cmd == "cache":
        if not args.split:
            raise SystemExit("--split is required for cache")
        cache(args)
    elif args.cmd == "train":
        run_train(args)
    elif args.cmd == "sweep":
        run_sweep(args)
    elif args.cmd == "demo":
        run_demo(args)
    elif args.cmd == "transfer":
        run_transfer(args)


if __name__ == "__main__":
    main()
