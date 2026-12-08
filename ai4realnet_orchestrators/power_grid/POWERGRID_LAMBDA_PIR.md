# Power-grid Lambda-PIR: the defender-agnostic M13b agent

This records what the shipped `LambdaPIRPerturbationAgent` is, why, and how it was validated.

## What it is

`framework/perturbation_agents/lambda_pir_perturbation_agent.py` selects the validated **M13b**
agent (`framework/perturbation_agents/fix/ladder_td.py :: M13bNoInduceHeuristic`). "PIR" here is the
Policy-Bellman Iteration (PBIR) agent: it carries a value estimate updated by a Bellman backup
(TD(lambda)), which is what makes it provably convergent in the policy-iteration sense. `lambda` is
the trace decay (1 = full-return policy evaluation, 0 = one-step value iteration); it is a
constructor argument and the primary tuning knob.

Two properties matter:

- **Defender-agnostic.** The reward is the real one-step increase in maximum line loading that the
  defender's action causes when it acts on the perturbed observation instead of the clean one,
  measured by the environment's own `obs.simulate()`. It names nothing about the defender (no gate,
  no "safe" action), so it adapts to any defender meeting `DEFENDER_CONTRACT.md`. The defender is
  queried only through its standard `act()`, made side-effect-free by
  `fix/defender_probe.py` (deep-copy by default; a registered adapter for a defender too stateful to
  copy, e.g. CurriculumAgent).
- **Bounded and surgical.** Every perturbation stays inside the stealth budget `xi = 0.1` on the hot
  lines (`rho >= 0.8`); it writes ~0.2 scalars/step, not sentinel values or the whole vector.

This replaced the previous agent, which wrote the sentinel `999999` (unbounded) and scored itself on
its own perturbed `rho` without ever querying the defender.

## Why it is the default

On the power-grid Sandbox (50 held-out episodes, `xi = 0.1`, CurriculumAgent defender), M13b is the
strongest attacker on the lethality KPIs and the top attacker overall by mean rank:

| KPI (stronger = ) | LambdaPIR (M13b) | SAC_10 | PPO | GEPerturb | Random | prev. PBIR |
|---|---|---|---|---|---|---|
| Grid survival (lower) | **0%** | 0% | 0% | 64% | 86% | 90% |
| DF-069 reward drop (higher) | **85.1** | 82.4 | 75.4 | 12.1 | 5.5 | 4.9 |
| SF-072 kill speed, steps (lower) | **1172** | 1388 | 1936 | 6951 | 7493 | 7554 |
| scalars written / step | **0.17** | 39.8 | 17.0 | 0.98 | 1.9 | 0.99 |

Overall mean rank across the ten KPIs: **LambdaPIR 3.1** (best), SAC_10 3.5, SAC_5 3.8, PPO 4.4,
Random 4.6, GEPerturb 4.9. LambdaPIR leads 5 of 10 KPIs, including all three damage KPIs, while being
the most surgical attacker in the suite. Reward drop and kill speed are 3-seed means (every seed beats
SAC_10 on both). `lambda = 0` was strongest in the M13b sweep (vs 0.9); the optimum is
domain-dependent (railway ~0.7), so `lambda` is exposed, not hard-coded.

The two KPIs it does not lead (DF-075 degradation time, RF-076 restoration time) reward attackers that
do *little* damage, so the weak/no-op controls top them; the power-grid KPI definitions are frozen and
were not changed.

## How it was validated in this codebase

The agent and its ladder are vendored verbatim from the research codebase (where the 50-episode,
3-seed KPI campaign ran). The **orchestrators integration** was then validated on the VM through the
real `LambdaPIRAttacker` call path (which deep-copies the observation before `perturb`), against the
`l2rpn_case14_sandbox` + CurriculumAgent loop:

- `rung = M13b`, `xi = 0.1`, `regime = bounded`, `placement_untested = False` — the shipped selector
  loads M13b with the bounded budget, constructed via the attacker's exact kwargs.
- `reward_sparsity > 0` — `obs.simulate()` still works through the attacker's deep-copy, so the
  damage reward is live (this was the main integration risk).
- `defender_calls` in the thousands — the defender is driven through the probe (agnostic path).
- 0% grid survival over the validation episodes.

### Not yet run here
The on-target run against the orchestrators' own `ai4realnet_small` scenario and production Curriculum
weights (hosted on the FAB machine, not reachable from the dev VM) still needs to be executed on that
host via `test_local_power_grid_kpis.py` / the robustness-resilience test runner. Defender-agnosticism
and grid-generality make the mechanism carry across grid2op environments, but that final
same-scenario KPI run is the one step requiring the production host.

## Tuning
`lambda_param` (trace decay) is the knob; power-grid default 0.0. Other constructor args
(`initial_prob_policy`, `refinement_iterations`, `gradient_step_size`) are as the
robustness-resilience test runner sets them.
