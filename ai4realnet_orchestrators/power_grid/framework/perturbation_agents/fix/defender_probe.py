"""The single boundary between an attacker and the defender it evaluates.

An attacker asks the defender "what would you do on this observation?" many times per step, on
hypothetical perturbed observations, and must not corrupt the defender's state or the real episode.
This module is the ONLY place that knows how to make such a query side-effect-free, so no attacker
contains defender-specific code and any conforming defender can be evaluated.

Policy (the evaluator's decision): the framework carries the burden, the defender team implements
nothing by default. A query is made safe in this order:

  1. a registered adapter for the defender's type (snapshot/restore), used for defenders too large
     or too stateful to copy per query, e.g. CurriculumAgent (see CurriculumAdapter below);
  2. a defender that declares a pure evaluation (``pure_act = True`` and an ``act`` with no side
     effects);
  3. otherwise a deep copy of the defender per query (the generic default: nothing is asked of the
     defender, its real state is never touched).

A new defender normally needs none of this: if it is cheap to copy it goes through path 3 with no
work; only when it is too expensive to copy does the framework (or its team) add an adapter.
"""
import copy

# (predicate, adapter_factory) pairs. A predicate takes the defender and returns True if its
# adapter applies; the factory builds the adapter. Kept as a registry so defender-specific
# knowledge lives here, never in an attacker.
_ADAPTERS = []


def register_adapter(predicate, factory):
    _ADAPTERS.append((predicate, factory))


def _call_act(defender, obs):
    """Query a defender for its action on obs, tolerating the two act() signatures in use."""
    try:
        return defender.act(obs, 0, False, simulated_act=True)
    except TypeError:
        return defender.act(obs, 0, False)


class DefenderProbe:
    """Wraps a defender and exposes one method, action(obs), that is always side-effect-free."""

    def __init__(self, defender):
        self.defender = defender
        self._adapter = None
        for predicate, factory in _ADAPTERS:
            try:
                if predicate(defender):
                    self._adapter = factory(defender)
                    break
            except Exception:
                pass
        inner = getattr(defender, "agent", None)
        self._pure = bool(getattr(defender, "pure_act", False)
                          or getattr(inner, "pure_act", False))

    def mode(self):
        if self._adapter is not None:
            return "adapter:" + type(self._adapter).__name__
        return "pure_act" if self._pure else "deepcopy"

    def action(self, obs):
        if self._adapter is not None:
            state = self._adapter.snapshot()
            try:
                return self._adapter.act(obs)
            finally:
                self._adapter.restore(state)
        if self._pure:
            return _call_act(self.defender, obs)
        return _call_act(copy.deepcopy(self.defender), obs)


# ------------------------------------------------------------------- reference adapter: Curriculum
def _is_curriculum(defender):
    """Duck-typed, so this module does not import CurriculumAgent: a defender whose inner agent
    advances an action queue and an overflow counter inside act()."""
    inner = getattr(defender, "agent", defender)
    return hasattr(inner, "next_actions") and hasattr(inner, "overflow_steps")


class CurriculumAdapter:
    """snapshot/restore for CurriculumAgent. All of its save/restore knowledge lives here and
    nowhere in the attackers. Byte-identical to the save/restore the attackers did inline before:
    next_actions is a generator (not copyable), so it is listed and rebuilt, and overflow_steps is
    saved and put back."""

    def __init__(self, defender):
        self.defender = defender
        self.inner = getattr(defender, "agent", defender)

    def act(self, obs):
        return _call_act(self.defender, obs)

    def snapshot(self):
        q = getattr(self.inner, "next_actions", None)
        queue = list(q) if q is not None else None
        if queue is not None:
            self.inner.next_actions = iter(queue)       # a generator consumed by listing it
        return (queue, getattr(self.inner, "overflow_steps", None))

    def restore(self, state):
        queue, overflow = state
        self.inner.next_actions = iter(queue) if queue is not None else None
        if overflow is not None:
            self.inner.overflow_steps = overflow


register_adapter(_is_curriculum, CurriculumAdapter)
