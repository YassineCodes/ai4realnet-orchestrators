"""
Lambda-PIR (PBIR) perturbation agent -- the shipped, defender-agnostic attacker.

This is the strongest validated configuration of the Lambda-PIR family. "PIR" here is the
Policy-Bellman Iteration (PBIR) agent: it carries a value estimate updated by a Bellman backup
(TD(lambda)), which is what makes it provably convergent in the policy-iteration sense. lambda is
the trace decay: lambda = 1 is the full-return policy-evaluation backup, lambda = 0 the one-step
value-iteration backup, and values in between interpolate.

Two properties matter for the campaign:

  * Defender-agnostic. The reward is the REAL one-step increase in maximum line loading that the
    defender's action causes when it acts on the perturbed observation instead of the clean one,
    measured by the environment's own obs.simulate(). It names nothing about the defender -- no
    gate, no "safe" action -- so it adapts to ANY defender meeting the contract in
    DEFENDER_CONTRACT.md. The defender is queried only through its standard act(), via
    fix/defender_probe.py, which makes every query side-effect-free (deep-copy by default; a
    registered adapter for a defender too stateful to copy, e.g. CurriculumAgent).

  * Bounded and surgical. Every perturbation stays inside the stealth budget xi = 0.1 on the hot
    lines (rho >= 0.8); it does not write sentinel values or touch the whole vector.

The validated agent and the ladder it is the top of live verbatim in ./fix/ (the rung is
ladder_td.M13bNoInduceHeuristic). This module selects that agent and gives it the shipped name and
default. lambda is exposed as a constructor argument and is the tunable knob; its best value is
domain-dependent (power-grid Sandbox: 0.0; railway: ~0.7), so the power-grid default is 0.0.

See POWERGRID_LAMBDA_PIR.md for the KPI ranking and the port/validation record.
"""

from perturbation_agents.fix.ladder_td import M13bNoInduceHeuristic as _LambdaPIRBase


class LambdaPIRPerturbationAgent(_LambdaPIRBase):
    """Shipped Lambda-PIR: the defender-agnostic M13b agent, with lambda defaulting to 0.0.

    The constructor signature is unchanged from the previous shipped agent (so
    LambdaPIRAttacker builds it exactly as before); it simply defaults lambda_param to the
    strongest validated power-grid value. Pass lambda_param explicitly to sweep it.
    """

    def __init__(self, *args, lambda_param: float = 0.0, **kwargs):
        super().__init__(*args, lambda_param=lambda_param, **kwargs)
