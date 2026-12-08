# Defender contract for the robustness and resilience evaluation framework

**Audience:** teams building a defender agent (operator policy) to be evaluated by this framework.
**Purpose:** state exactly what a defender must provide so the evaluator can run any defender,
not only CurriculumAgent, against the attacker suite and produce the KPIs.

The evaluator attacks your agent by **perturbing the observations it sees**, within a small
stealth budget, and measuring how much worse the real grid becomes because of how your agent
reacts. To do this fairly and without corrupting your agent, the framework needs the guarantees
below. Most are already satisfied by a standard grid2op agent; the one that usually needs
attention is **side-effect-free evaluation** (point 2).

---

## 1. Standard agent interface

Your agent is a grid2op-style policy:

```python
action = agent.act(observation, reward=0.0, done=False)
```

- `observation` is a standard grid2op `BaseObservation` for the environment under test.
- The returned `action` is a standard grid2op action, so it can be applied with
  `observation.simulate(action)` (see point 3).
- You provide a load entry point: a class plus a factory/`load()` that returns a ready agent,
  with its model files and dependency list. The framework must be able to construct it without
  editing your code.

## 2. Side-effect-free evaluation (how the framework protects your agent's state)

The attacker asks your agent, many times per environment step, **"what would you do on this
observation?"** for several candidate (perturbed) observations, before the real step is taken.
These queries must not change your agent's internal state or the real episode.

**By default you do nothing.** The framework makes each query safe by **deep-copying your agent**
and querying the copy, then discarding it. Your real agent is never touched. This needs no code
from you and is the standard path.

**Only if your agent is too large or too stateful to copy per query** (a big model, or state the
framework cannot see, such as a consumed generator) do we need one of the following from you, and
we will tell you when we hit that case:

- **A pure evaluation call** `act(obs, simulated_act=True)` that mutates no internal state; or
- **`snapshot()` / `restore(state)`** so the framework saves state, queries, and restores it.

CurriculumAgent is exactly the "too large/stateful to copy" case (a trained model plus an internal
action queue and overflow counter advanced inside `act`). The framework ships a small adapter for
it (Appendix A); your team does not write that unless your agent hits the same limit.

## 3. Actions must be simulatable

The evaluator measures damage with `observation.simulate(action, time_step=1)` on the true
(unperturbed) state. Your action must be a valid argument to it (any standard grid2op action is).
Do not return raw tensors, custom objects, or actions outside the environment's action space.

## 4. Observation fields

The attacker's threat model is defined on standard observation fields (line loadings `rho`, line
flows `p_or`, etc.). Consume the standard grid2op observation. If your agent needs a custom encoding,
compute it *inside* `act` from the standard observation; do not require the framework to feed a
custom observation, or the perturbation budget cannot be defined on comparable units.

## 5. Determinism under evaluation

Given the same observation and the same internal state, `act` must return the same action. If your
policy is stochastic, expose a seed or include the RNG in `snapshot`/`restore` so a query is
reproducible. Non-reproducible queries make the damage measurement noise, not signal.

## 6. No hidden dependence on call cadence

Your agent may be queried on hypothetical observations out of order and more often than once per
step. Any state that this could disturb must be covered by `snapshot`/`restore` (point 2). Beyond
that, assume the normal `reset()` at episode start and `act()` per step.

## 7. Packaging and declaration

Hand over: the agent class, a `load()` returning a constructed instance, model/weight files, a
dependency list, and a one-line declaration of which evaluation mode you support (2a, 2b, or 2c)
and whether the policy is deterministic. A tiny `conforms()` self-check is welcome but optional.

---

## What the framework guarantees to you

- It perturbs only the observation your agent reads, within the published stealth budget. It never
  edits your weights, your action, or the real environment state behind your back.
- It restores any state it snapshots. Outside the snapshot/restore window your agent runs exactly
  as it would unattacked.
- The unperturbed ("clean") run of your agent is always measured as the baseline, so the KPIs are
  the *change* your agent suffers under attack, not an absolute score.

## Note on the attackers (so you know what you face)

The attackers differ in how much they need from your agent. In short: the black-box attackers work
on any contract-conforming defender with no changes; one attacker (GEPerturb) additionally needs
your agent to expose per-action scores; the trained-net attackers are retrained by the evaluator
against your agent.

- **Black-box, adapts to any defender (no retraining):** the Lambda PIR family (PIR, PBIR, PVIR).
  These query your agent only through the standard `act()` (via the framework's probe) and learn
  to attack whatever it does. If your agent meets this contract, these just work. On power grid
  the Lambda PIR agent is currently the strongest attacker by lethality, so if your defender holds
  up against it you are in good shape.
- **Grey-box (needs per-action scores, not differentiability):** GEPerturb estimates gradients by
  **finite differences** -- it nudges the observation and watches how your agent's per-action
  probabilities shift. It therefore needs your policy to expose a per-action probability/logit
  output (a `.model` mapping an observation to action scores), but it does **not** need your agent
  to be differentiable. It already handles Keras Sequential, Keras Functional and SavedModel. It
  does **not** apply to a defender that exposes only a single chosen action with no per-action
  scores; for such a defender the evaluator either skips GEPerturb or uses a fully black-box
  variant. Nothing for you to do either way; this only tells you which attacks a given defender
  faces.
- **Trained nets (retrained by the evaluator):** PPO, SAC, and RLPerturb are neural-net attackers
  trained against a specific defender. To evaluate your defender fairly the evaluator retrains them
  against it with the training harness; a net frozen on CurriculumAgent is not a fair test of a
  different defender. This is the evaluator's job, not yours, but it is why a defender swap is not
  instant.
- **Random baselines** (Random, RandomH*): defender-independent controls; nothing to coordinate.

---

## Appendix A. Reference adapter: CurriculumAgent

CurriculumAgent predates this contract and is stateful (an internal action queue `next_actions`
and an `overflow_steps` counter advanced inside `act`). It is wrapped so it satisfies option 2b
without changing the agent:

```python
class CurriculumAdapter:
    def __init__(self, agent):
        self.agent = agent
    def act(self, obs, reward=0.0, done=False, simulated_act=True):
        return self.agent.act(obs, reward, done, simulated_act=simulated_act)
    def snapshot(self):
        inner = getattr(self.agent, "agent", self.agent)
        q = inner.next_actions
        queue = list(q) if q is not None else None     # a generator cannot be copied
        if queue is not None:
            inner.next_actions = iter(queue)
        return {"next_actions": queue, "overflow_steps": getattr(inner, "overflow_steps", None)}
    def restore(self, s):
        inner = getattr(self.agent, "agent", self.agent)
        inner.next_actions = iter(s["next_actions"]) if s["next_actions"] is not None else None
        if s["overflow_steps"] is not None:
            inner.overflow_steps = s["overflow_steps"]
```

All CurriculumAgent-specific knowledge lives here, in the adapter, and nowhere in the attackers.
A new defender either satisfies 2a/2b directly or ships its own small adapter like this one.
