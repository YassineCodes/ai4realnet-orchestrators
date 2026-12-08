# Railway defender interface

This describes what a defender agent must provide so the railway robustness/resilience
benchmark can evaluate it. The perturbation attackers (including Lambda-PIR and GEPerturb)
are defender-agnostic: they query the defender through the methods below and do not read its
internals. A defender that meets this interface can be evaluated without any change to the
attackers or the test runner.

A defender is a subclass of `framework/defenders.py :: RailwayDefender`.

## 1. Required

```python
class MyDefender(RailwayDefender):
    def act(self, obs_dict) -> dict:
        """Choose actions for all active agents. No side effects.

        obs_dict: {agent_handle: TreeObs Node}   (Flatland tree observation per train)
        returns:  {agent_handle: int action}     (Flatland RailEnvActions, 0..4)
        """
```

`act()` is the only method strictly required to be evaluated. It **must be side-effect-free**:
it returns the action the policy would take and must not advance the environment. The framework
advances the environment itself, once per step; a defender that steps inside `act()` races the
environment ahead of the framework (query-based attackers call `act()` several times per step to
score candidates) and corrupts the episode.

Optional lifecycle hook:

```python
    def reset(self, seed=None):
        """Drop any per-episode cache. Called once before each episode."""
```

Implement `reset()` if your policy caches anything per map or per episode (for example a
shortest-path cache), so a reused policy does not carry state across episodes.

## 2. Observation and action format

- **Observation** is a dict `{agent_handle: Node}`, one Flatland `TreeObs` node per active train.
  Inactive trains are absent from the dict.
- **Action** is a Flatland `RailEnvActions` integer in `0..4` (do-nothing, left, forward, right,
  stop). Return one per handle present in `obs_dict`.

## 3. Ready-made wrappers

If your policy already has one of these shapes, use the existing wrapper in `defenders.py`
instead of writing a subclass:

- `ObsPolicyDefender(policy)` — for any observation-based policy with
  `act_many(handles, obs_list)` (trained RL agents: PPO, DQN, and so on). This is the common case.
- `ShortestPathDefender(env, policy=None)` — wraps Flatland's `ShortestPathPolicy`.
- `DoNothingDefender()` — baseline that always returns action 0.

## 4. Strongest evaluation: corruption-aware queries (recommended)

`act()` alone lets the benchmark run, but the learned and greedy attackers score their candidate
perturbations by how much they would move the defender's decision. To give them a real signal,
a defender should also expose how a candidate corruption would change its output:

```python
    def action_probs(self, obs_dict) -> Optional[np.ndarray]:
        """Action probabilities of the acting train on the CLEAN observation.
        Return None when the policy cannot be queried; None means 'no signal',
        not 'no disruption'. No side effects."""

    def action_probs_with_corruption(self, obs_dict, ctype, severity=1.0) -> Optional[np.ndarray]:
        """Action probabilities under a candidate corruption. No side effects."""

    def act_with_corruption(self, obs_dict, ctype, severity=1.0) -> dict:
        """The action the policy would take under a candidate corruption. No side effects."""
```

**Why this matters.** The disruption reward (`utils.query_disruption_reward`) is the drop in the
probability the defender assigns to the action it would have taken on the clean observation. It is
computed from `action_probs` and `action_probs_with_corruption`. A defender that does not expose
these makes the attackers fall back to an observation-only surrogate reward, which is documented in
the code as making the attackers **weaker than random**, so the evaluation understates how
vulnerable the defender is. Exposing the probability methods gives a fair, strong evaluation.

**When a corruption-aware method is needed at all.** If your policy reads the `obs_dict` that is
passed in (the usual case for an observation-based policy), a corruption applied to `obs_dict`
already reaches the policy, so `action_probs` can be implemented simply as the softmax of the
policy's logits on the given observation, clean or corrupted. A separate `*_with_corruption` method
is only needed when the policy reads a *different* observation than the `obs_dict` passed here (for
example a policy that consumes its own internal state), because then the corruption has to be
applied to the observation the policy actually reads.

Candidate `ctype` values the attackers pass are:
`"blank"`, `"conflict"`, `"target"`, `"speed"`, `"direction"`, `"malfunction"`;
`severity` is a non-negative float.

## 5. Checklist

- [ ] Subclass `RailwayDefender` (or use `ObsPolicyDefender` / `ShortestPathDefender`).
- [ ] `act(obs_dict) -> {handle: int}`, side-effect-free (does not step the environment).
- [ ] `reset(seed=None)` if the policy caches per-episode state.
- [ ] Recommended: `action_probs` and `action_probs_with_corruption` (and `act_with_corruption`)
      so the learned attackers score fairly; without them the evaluation uses a weak fallback.
- [ ] Every query method returns without mutating the environment or the policy's episode state.
