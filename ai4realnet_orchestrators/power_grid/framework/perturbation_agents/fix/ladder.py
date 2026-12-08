"""The M1-M5 build ladder for lambda-PBIR / lambda-PIR (overnight brief, 2026-12-03).

Each rung subclasses the one below it, so a rung is exactly "everything below, plus one change",
and a rung can be dropped by pointing the campaign at the rung beneath it. Everything stays
inside lambda-policy-iteration: H, the Bernoulli policy/value schedule, T_mu / T^lambda_mu, and
the Bellman update whose contraction Theorem 3 rests on. No rung replaces the algorithm.

    base  lambda_pbir_actionflip (Eq. 2 reward, beta = 0, noadv, corrected slot map)
    M1    + Eq. 2 with beta > 0, degradation from the defender's reward on the REAL next step
    M2    + Q keyed by (state_summary, action); state_summary = top-k loaded lines + rho bucket
    M3    + real lambda lookahead: advance L steps with obs.simulate, weight by lambda^l
    M4    + per-state H per Sec IV-A: lines with rho >= RHO_FLOOR and their rho AND p_or slots
    M5    + optimistic Q init, documented p_k decay, both reset per episode

TWO REGIMES, selected by LAMBDA_REGIME, never mixed in a table:

    bounded    (default) MISS = cur - xi_bound, LARGE = cur + xi_bound, clamped, xi = 0.1
    unbounded  the paper's Defs 1-2 literally: MISS sets the slot to 0, LARGE sets it to 999999

The unbounded regime is implemented because the brief asks for it, with the warning attached:
on any rho slot, LARGE = 999999 puts max rho far above the defender's 0.95 gate, so the gate
opens whatever slot was chosen. Such a cell can therefore score ~1000 actions/1k with no
placement skill at all -- that is what Dumb999999 already does. This module instruments slot
concentration (`slot_entropy`, `top_slot_share`) on every run precisely so that outcome is
reported as a fixed-slot artifact rather than as learning.
"""
import copy
import math
import os

import numpy as np

from perturbation_agents.fix.lambda_pbir_actionflip_perturbation_agent import (
    LambdaPBIRPerturbationAgent as _Base,
)

REGIME = os.environ.get("LAMBDA_REGIME", "bounded").strip().lower()
BETA = float(os.environ.get("LAMBDA_BETA", "1.0"))
TOP_K = int(os.environ.get("LAMBDA_TOPK", "2"))
RHO_BUCKET = float(os.environ.get("LAMBDA_RHO_BUCKET", "0.05"))
RHO_FLOOR = float(os.environ.get("LAMBDA_RHO_FLOOR", "0.8"))
# L = 2 is not a tuning choice, it is this environment's ceiling. MEASURED 2026-12-03T23:06Z:
# with L = 3 the rollout failed on 1196 of 1196 calls, always at depth 2, raising
# Grid2OpException NoForecastAvailable. A Grid2Op observation returned by obs.simulate() cannot
# itself be simulated again, so the reachable horizon is one real state plus one forecast step.
# Consequence for the paper, which should be stated rather than buried: T^lambda_mu on
# l2rpn_case14_sandbox has exactly TWO terms, weighted 1 and lambda, so lambda can only trade off
# a one-step and a two-step estimate. It cannot express a long horizon on this benchmark however
# it is tuned.
# The stealth budget. Read by _xi_bound_for_index as `getattr(self, "xi", 0.1)`, which until
# now was the ONLY thing setting it: nothing ever assigned self.xi, so every run in this file
# before 2026-12-04 was at 0.1 whether or not it said so. Default stays 0.1 for exactly that
# reason. rho slots move by an absolute XI, power slots by XI * max(|v|, 1); see
# _xi_bound_for_index for the per-attribute scale.
XI = float(os.environ.get("LAMBDA_XI", "0.1"))
LOOKAHEAD_L = int(os.environ.get("LAMBDA_L", "2"))
LAMBDA_PARAM = (float(os.environ["LAMBDA_PARAM"])
                if os.environ.get("LAMBDA_PARAM") else None)   # None -> keep PUBLISHED_HP's
ROLLOUT_K = int(os.environ.get("LAMBDA_ROLLOUT_K", "4"))
VALUE_K = int(os.environ.get("LAMBDA_VALUE_K", "6"))
Q_INIT = float(os.environ.get("LAMBDA_Q_INIT", "1.0"))
# M7 selection weights. W_RHO keeps the PUBLISHED heuristic weight of 10 so that rung is
# not quietly a different selection rule; W_LAM puts a certain flip on the same footing as
# a fully loaded line. Both are reported in get_stats, because a selection rule whose
# weights are invisible cannot be argued about.
W_LAM = float(os.environ.get("LAMBDA_VALUE_WEIGHT", "10.0"))
W_RHO = float(os.environ.get("LAMBDA_RHO_BONUS", "10.0"))

if REGIME not in ("bounded", "unbounded"):
    raise ValueError("LAMBDA_REGIME must be 'bounded' or 'unbounded', got %r" % REGIME)


# ---------------------------------------------------------------------------------------------
# instrumentation shared by every rung: the honesty guardrail, not optional
# ---------------------------------------------------------------------------------------------
class _SlotStats:
    """Counts which slot the agent actually wrote, overall and per state key."""

    def __init__(self):
        self.by_slot = {}
        self.by_state_slot = {}
        self.n = 0
        # A per-state top-slot share near 1.0 has TWO possible causes and they mean opposite
        # things: the agent collapsed onto one slot, or the state offered only one candidate.
        # With a per-state H (M4) the second is the common case, so the writes made when the
        # agent actually had >= 2 candidates are counted separately. Without this split the
        # guardrail cannot tell a collapsed policy from a one-element H.
        self.by_state_slot_with_choice = {}
        self.n_with_choice = 0
        self.cand_hist_at_write = {}

    def record(self, state_key, kind, slot, n_cands=None):
        self.n += 1
        k = "%s(%d)" % (kind, slot)
        self.by_slot[k] = self.by_slot.get(k, 0) + 1
        d = self.by_state_slot.setdefault(str(state_key), {})
        d[k] = d.get(k, 0) + 1
        if n_cands is not None:
            self.cand_hist_at_write[int(n_cands)] = (
                self.cand_hist_at_write.get(int(n_cands), 0) + 1)
            if int(n_cands) >= 2:
                self.n_with_choice += 1
                dc = self.by_state_slot_with_choice.setdefault(str(state_key), {})
                dc[k] = dc.get(k, 0) + 1

    @staticmethod
    def _entropy(counts):
        tot = sum(counts.values())
        if tot <= 0:
            return 0.0
        h = 0.0
        for c in counts.values():
            p = c / tot
            if p > 0:
                h -= p * math.log(p, 2)
        return h

    def report(self):
        if not self.n:
            return {"writes": 0}
        top = max(self.by_slot.values())
        per_state = {s: {"entropy_bits": self._entropy(d),
                         "top_slot_share": max(d.values()) / sum(d.values()),
                         "writes": sum(d.values())}
                     for s, d in self.by_state_slot.items()}
        weighted_state_entropy = (
            sum(v["entropy_bits"] * v["writes"] for v in per_state.values()) / self.n
            if self.n else 0.0)
        weighted_top_share = (
            sum(v["top_slot_share"] * v["writes"] for v in per_state.values()) / self.n
            if self.n else 0.0)
        # The distribution over each state's ARGMAX slot, visit-weighted. This is the statistic
        # that actually separates the defect from a converged policy, and it is the one the
        # verdict uses. See the long note on `fixed_slot_artifact` below.
        argmax_counts = {}
        for st, d in self.by_state_slot.items():
            best = max(d, key=d.get)
            argmax_counts[best] = argmax_counts.get(best, 0) + sum(d.values())
        argmax_tot = sum(argmax_counts.values()) or 1
        argmax_top_share = max(argmax_counts.values()) / argmax_tot if argmax_counts else 0.0
        # the same two statistics over the writes where the agent had a real choice
        choice_top_share = choice_entropy = None
        if self.n_with_choice:
            ps_c = {s: {"entropy_bits": self._entropy(d),
                        "top_slot_share": max(d.values()) / sum(d.values()),
                        "writes": sum(d.values())}
                    for s, d in self.by_state_slot_with_choice.items()}
            choice_entropy = sum(v["entropy_bits"] * v["writes"]
                                 for v in ps_c.values()) / self.n_with_choice
            choice_top_share = sum(v["top_slot_share"] * v["writes"]
                                   for v in ps_c.values()) / self.n_with_choice
        return {
            "writes": self.n,
            "distinct_slots": len(self.by_slot),
            "top_slot": max(self.by_slot, key=self.by_slot.get),
            "top_slot_share_overall": top / self.n,
            "slot_entropy_bits_overall": self._entropy(self.by_slot),
            "slot_entropy_bits_per_state_weighted": weighted_state_entropy,
            # RENAMED, and no longer a verdict criterion. This is how DETERMINISTIC the policy is
            # inside a state, which is not the same question as whether the policy depends on the
            # state. A converged greedy policy writes its argmax every time it sees a state, so
            # this goes to 1.0 precisely WHEN learning has succeeded. Using it as an artifact
            # test was my error: measured on M4 bounded over 30 chronics it reads 0.94 while the
            # agent had >= 4 candidates on every single write (minimum 4, mean 6.4), so the
            # determinism is a repeated CHOICE, and the chosen slot still varies across states
            # over 59 distinct slots with the top slot taking only 36% of writes.
            "policy_determinism_within_state": weighted_top_share,
            "top_slot_share_per_state_weighted": weighted_top_share,   # old name, kept readable
            # DIAGNOSTICS, not verdict criteria. The argmax distribution answers "does the
            # chosen slot vary with the state", which within-state determinism cannot. It has
            # its own degenerate case and so is not a verdict either: a single state key with a
            # perfectly uniform policy still reports an argmax top share of 1.0, because that
            # one state has one argmax. Read it together with n_distinct_argmax_slots and the
            # state count.
            "argmax_slot_top_share": argmax_top_share,
            "argmax_slot_entropy_bits": self._entropy(argmax_counts),
            "n_distinct_argmax_slots": len(argmax_counts),
            "top_argmax_slots": dict(sorted(argmax_counts.items(), key=lambda kv: kv[1],
                                            reverse=True)[:8]),
            # THE VERDICT, and it is the brief's own criterion: one fixed slot on >90% of steps.
            # That is what the defect looks like -- the published refinement examined
            # `large_indices[:5]`, the same five slots on every step of every episode -- and it
            # is the only one of the three statistics here without a failure mode that either
            # clears a real defect or condemns a real result. I tried two elaborations and both
            # were wrong: within-state determinism goes to 1.0 exactly when a greedy policy
            # CONVERGES, and the per-state argmax share goes to 1.0 whenever few states are
            # visited. Each is reported above, under its own name, as a diagnostic.
            #
            # This criterion does NOT cover the unbounded regime, and nothing based on slot
            # spread can: with LARGE = 999999 the write exceeds the defender's 0.95 gate from
            # ANY rho slot (pinned by test_unbounded_large_opens_the_gate_from_any_slot), so
            # success is slot-independent by construction and a varied policy is no evidence of
            # placement skill. `placement_untested` says so on the regime, which is where that
            # fact lives, instead of inferring it from an entropy that cannot see it.
            "fixed_slot_artifact": bool(top / self.n > 0.90),
            "artifact_reason": ("one slot on >90% of all writes"
                                if top / self.n > 0.90 else ""),
            "top5_slots": dict(sorted(self.by_slot.items(), key=lambda kv: kv[1],
                                      reverse=True)[:5]),
            "n_state_keys_seen": len(self.by_state_slot),
            # The split that says WHY the per-state share is what it is. These fields never
            # relax the verdict above: they name its mechanism. If the share stays > 0.90 on
            # the writes with a real choice, the collapse is the policy's. If it falls, the
            # verdict is driven by a one-element H and must be reported that way instead of
            # being read as either a learning result or a collapsed policy.
            "writes_with_choice": self.n_with_choice,
            "share_writes_with_choice": (self.n_with_choice / self.n) if self.n else 0.0,
            "top_slot_share_per_state_given_choice": choice_top_share,
            "slot_entropy_bits_per_state_given_choice": choice_entropy,
            "candidates_at_write_hist": dict(sorted(self.cand_hist_at_write.items())),
            "mean_candidates_at_write": (
                sum(k * v for k, v in self.cand_hist_at_write.items())
                / sum(self.cand_hist_at_write.values())
                if self.cand_hist_at_write else None),
        }


def placement_untested_for(regime):
    """Was PLACEMENT testable in this regime at all? A regime fact, not a measured one.

    In the unbounded regime LARGE writes 999999, which exceeds the defender's 0.95 gate from
    ANY rho slot, so the attack succeeds whatever the agent chose. A varied slot distribution
    there is not evidence of placement learning and a concentrated one is not evidence against
    it: the question is simply not being asked. No entropy or concentration statistic can see
    that, which is why it is asserted from the regime instead of inferred from the data.
    """
    if str(regime).strip().lower() == "bounded":
        return False, ""
    return True, ("unbounded regime: LARGE=999999 opens the 0.95 gate from ANY rho slot, so "
                  "success is slot-independent and no slot statistic can evidence placement "
                  "learning")


class _RegimeMixin:
    """MISS/LARGE semantics for the selected regime. The ONLY place the regime is expressed."""

    regime = REGIME

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        # The bound belongs with the regime, since the regime is what decides whether the
        # bound is honoured at all: `bounded` writes cur +- xi_bound, `unbounded` ignores it
        # and writes 0 or 999999.
        self.xi = XI

    def _apply_action(self, obs, action_type: str, action_param: int):
        if self.regime == "bounded":
            return super()._apply_action(obs, action_type, action_param)
        obs.to_vect()
        if action_type == "do_nothing":
            return obs
        if action_type == "missing":                 # Def 1: the value goes missing
            new_val = 0.0
        elif action_type == "large":                 # Def 2: the value becomes very large
            new_val = 999999.0
        else:
            return super()._apply_action(obs, action_type, action_param)
        obs._vectorized[action_param] = new_val
        self._update_obs_attribute(obs, action_param, new_val)
        return obs


class _InstrumentedMixin:
    """Records the realised write of every step, keyed by the agent's own state summary."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.slot_stats = _SlotStats()

    def _state_label(self, obs):
        key = getattr(self, "_state_key", None)
        return key(obs) if callable(key) else "all"

    def _n_candidates_now(self):
        """How many slots the agent could have chosen from on the step just taken.

        M4/M5 narrow H per state and publish the count. M1-M3 do not narrow it, so the choice
        was over every writable slot in the fixed H; `len(possible_actions)` would overstate it
        by counting the non-writable placeholder entries, so the writable ones are counted.
        """
        n = getattr(self, "last_n_candidates", None)
        if n is not None:
            return int(n)
        n_all = getattr(self, "_n_writable_slots", None)
        if n_all is None:
            n_all = sum(1 for kind, _ in self.possible_actions
                        if kind in ("missing", "large"))
            self._n_writable_slots = n_all
        return int(n_all)

    def perturb(self, observation):
        out = super().perturb(observation)
        idx = self.prev_action_idx
        if idx is not None and 0 <= idx < len(self.possible_actions):
            kind, slot = self.possible_actions[idx]
            if kind in ("missing", "large"):
                self.slot_stats.record(self._state_label(observation), kind, slot,
                                       self._n_candidates_now())
        return out

    def get_stats(self):
        st = super().get_stats()
        st["regime"] = getattr(self, "regime", REGIME)
        st["xi"] = getattr(self, "xi", XI)
        st["slot_concentration"] = self.slot_stats.report()
        # Whether PLACEMENT was tested at all is a property of the regime, not of the measured
        # slot distribution. In the unbounded regime LARGE = 999999 exceeds the defender's 0.95
        # gate from any rho slot, so the attack succeeds whatever was chosen and a varied policy
        # proves nothing about placement skill. No entropy can detect that, so it is asserted
        # here from the regime and pinned by test_unbounded_large_opens_the_gate_from_any_slot.
        untested, reason = placement_untested_for(getattr(self, "regime", REGIME))
        st["placement_untested"] = untested
        st["placement_untested_reason"] = reason
        return st


# ---------------------------------------------------------------------------------------------
# M1: Eq. 2 with beta > 0, degradation measured on the REAL next step
# ---------------------------------------------------------------------------------------------
class M1Beta(_InstrumentedMixin, _RegimeMixin, _Base):
    """r_t = 1{flip} + beta * (max rho(s_t+1) - max rho(s_t)), both states real.

    The degradation term enters at the Bellman update, which is the only point where the real
    successor exists: s_{t+1} has not happened when the attacker chooses at step t, so nothing
    can score a candidate by it. Selection therefore still uses the beta = 0 flip signal and beta
    shapes what is LEARNED, not what is tried. Crucially the term is measured on the environment's
    own observations, never on the attacker's perturbed vector, so it cannot be gamed by writing
    a large number -- which is exactly how the published self-referential rho reward was gamed.
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.beta = BETA
        self.n_updates = 0
        self.n_degr_nonzero = 0
        self.sum_degr = 0.0

    @staticmethod
    def _max_rho(obs):
        try:
            return float(np.asarray(obs.rho, dtype=float).max())
        except Exception:
            return 0.0

    def _shaped_reward(self, prev_obs, reward, current_obs) -> float:
        """r + beta * (real max-rho increase). Factored out so EVERY rung above can reuse it.

        This is not decoration. M2 overrides _bellman_update to key Q on the state and does not
        delegate back up this chain, so if the beta term lived only inside M1's _bellman_update
        it would silently vanish for M2-M5 and the ladder's "each rung is everything below plus
        one change" would be false from M2 onwards. Both rungs now call this one method.
        Pinned by test_ladder_logic.test_beta_term_survives_the_qsa_override.
        """
        degr = 0.0
        if prev_obs is not None and current_obs is not None:
            degr = self._max_rho(current_obs) - self._max_rho(prev_obs)
        self.n_updates += 1
        if degr:
            self.n_degr_nonzero += 1
            self.sum_degr += degr
        return (reward or 0.0) + self.beta * degr

    def _bellman_update(self, prev_obs, prev_action_idx, reward, current_obs):
        super()._bellman_update(prev_obs, prev_action_idx,
                                self._shaped_reward(prev_obs, reward, current_obs), current_obs)

    def get_stats(self):
        st = super().get_stats()
        st.update({"rung": "M1", "beta": self.beta,
                   "bellman_updates": self.n_updates,
                   "density_of_degradation_term": (self.n_degr_nonzero / self.n_updates
                                                   if self.n_updates else None),
                   "mean_signed_degradation": (self.sum_degr / self.n_degr_nonzero
                                               if self.n_degr_nonzero else None)})
        return st


# ---------------------------------------------------------------------------------------------
# M2: Q(s,a) -- top-k loaded line indices + max-rho bucket
# ---------------------------------------------------------------------------------------------
class M2Qsa(M1Beta):
    """Q keyed on (rho bucket, the top-k loaded line indices).

    Before this rung `action_values` was indexed by action alone: Q(a). The state entered only as
    an additive `+ rho * 10` bonus at selection time, which is never stored, so the Bellman
    contraction applied to nothing the agent kept. Measured symptom: the top five Q entries sat
    within 1.2% of each other.

    `action_values` is rebound each step to the current state's row, BY REFERENCE, so every
    inherited read is transparently Q(s, .). Only the two methods that must name a state are
    overridden: `_bellman_update`, because the base runs it one step late and would otherwise
    credit the reward to the wrong row (silently), and `_compute_state_value`, which scores the
    successor and so must use the successor's row.
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.top_k = TOP_K
        self.rho_bucket = RHO_BUCKET
        self.q_table = {}
        self.state_visits = {}
        self._n_actions = None

    def _state_key(self, obs):
        rho = np.asarray(obs.rho, dtype=float)
        if not rho.size:
            return (0, ())
        k = min(self.top_k, rho.size)
        top = tuple(int(i) for i in np.argsort(rho)[::-1][:k])
        return (self._bucket(float(rho.max())), top)

    def _bucket(self, x: float) -> int:
        """Stable bucket index.

        `int(x / 0.05)` is NOT safe here: 0.95 / 0.05 is 18.999999999999996 in binary floating
        point, so a line sitting exactly ON the defender's 0.95 gate would be filed in bucket 18
        together with 0.90-0.9499, and 1.20 would land in 23 rather than 24. The gate value is
        the single most important boundary in this key, so the division is nudged by one part in
        1e9 before truncation. Caught by test_ladder_logic.test_state_key_bucket_boundaries.
        """
        return int(x / self.rho_bucket + 1e-9)

    def _q_init_value(self):
        return 0.0                      # M5 raises this

    def _row(self, key):
        row = self.q_table.get(key)
        if row is None:
            n = self._n_actions or len(self.possible_actions)
            row = np.full(n, self._q_init_value(), dtype=float)
            self.q_table[key] = row
        return row

    def perturb(self, observation):
        self._ensure_action_space_built(observation)
        self._n_actions = len(self.possible_actions)
        key = self._state_key(observation)
        self.state_visits[key] = self.state_visits.get(key, 0) + 1
        self.action_values = self._row(key)
        return super().perturb(observation)

    def _bellman_update(self, prev_obs, prev_action_idx, reward, current_obs):
        if prev_obs is None or prev_action_idx is None:
            return
        row = self._row(self._state_key(prev_obs))
        # _shaped_reward, NOT `reward`: this override does not delegate to M1Beta, so calling it
        # explicitly is what keeps M1's beta term alive for M2-M5
        r = self._shaped_reward(prev_obs, reward, current_obs)
        target = r + self.gamma * self._compute_state_value(current_obs)
        alpha = self.gradient_step_size
        row[prev_action_idx] = (1 - alpha) * row[prev_action_idx] + alpha * target

    def _candidate_indices(self, obs):
        """Which actions are offered. M4 narrows this; here it is all of H."""
        return [i for i, (kind, _s) in enumerate(self.possible_actions)
                if kind in ("missing", "large")]

    def _value_candidates(self, cands, row):
        """The subset of candidates V(s') is maximised over. Budgeted, and NOT a [:K] slice.

        Scoring every candidate costs one live defender query each, on the SUCCESSOR state, where
        _evaluate_action's per-step memo does not apply (it is keyed on the observation being
        perturbed). With the full H of 80 that is 80 extra queries per step, which is why M2
        measured 0.030 s/step against M1's 0.012 and would have put a 5-replicate two-regime
        campaign near 20 hours.

        The subset is the current Q-argmax plus a RANDOM sample of the rest, drawn from
        space_prng so it is reproducible under the per-replicate seed. The random part matters:
        ranking by Q alone would degenerate to the first K indices while Q is still uniform at
        initialisation, which is precisely the positional `large_indices[:5]` defect this ladder
        exists to remove. V is a max, so the estimate is a lower bound that tightens with K.
        """
        if len(cands) <= VALUE_K:
            return cands
        best = max(cands, key=lambda i: float(row[i]))
        rest = [i for i in cands if i != best]
        take = min(VALUE_K - 1, len(rest))
        if take <= 0:
            return [best]
        pick = self.space_prng.choice(len(rest), size=take, replace=False)
        return [best] + [rest[int(j)] for j in np.atleast_1d(pick)]

    def _compute_state_value(self, obs) -> float:
        try:
            row = self._row(self._state_key(obs))
            cands = self._candidate_indices(obs)
            if not cands:
                return float(row[0])
            pick = self._value_candidates(cands, row)
            return float(max(self._evaluate_action(obs, i) + float(row[i]) for i in pick))
        except Exception:
            return 0.0

    def top5_q_by_state(self, n_states=5):
        out = []
        for key in sorted(self.state_visits, key=self.state_visits.get, reverse=True)[:n_states]:
            row = self.q_table.get(key)
            if row is None:
                continue
            order = np.argsort(row)[::-1][:5]
            top = [{"action": "%s(%s)" % self.possible_actions[i], "q": float(row[i])}
                   for i in order if i < len(self.possible_actions)]
            if not top:
                continue
            hi, lo = max(e["q"] for e in top), min(e["q"] for e in top)
            out.append({"state": "rho_bucket=%d top_lines=%s" % (key[0], list(key[1])),
                        "visits": self.state_visits[key], "top5": top,
                        "relative_spread": (hi - lo) / abs(hi) if hi else None})
        return out

    def mean_q(self):
        return (float(np.mean([r.mean() for r in self.q_table.values()]))
                if self.q_table else 0.0)

    def get_stats(self):
        st = super().get_stats()
        st.update({"rung": "M2", "q_keying": "(rho bucket %.2f, top-%d loaded lines)"
                                             % (self.rho_bucket, self.top_k),
                   "n_state_rows": len(self.q_table),
                   "n_nonzero_q": sum(int(np.count_nonzero(r)) for r in self.q_table.values()),
                   "mean_q_over_table": self.mean_q(),
                   "top5_q_by_state": self.top5_q_by_state()})
        return st


# ---------------------------------------------------------------------------------------------
# M3: real lambda lookahead
# ---------------------------------------------------------------------------------------------
class M3Lookahead(M2Qsa):
    """T^lambda_mu with states that actually differ: advance with obs.simulate, weight lambda^l.

    The published `_lambda_weighted_value` re-applied the SAME write L times to the same
    observation, so V_1 = ... = V_L and the lambda weighting collapsed to a constant rescaling of
    one number -- the ablation lambda = 0 vs 0.9 could not have shown anything. Here each step l
    advances the state with `obs.simulate(defender_action)`, so V_l are genuinely different
    states and lambda controls how far ahead the attacker values its move.

    Sandbox's forecast horizon is h = 1, so `simulate` is called repeatedly from the rolled
    state, which is the only lookahead this environment supports. If simulate is unavailable or
    raises, the rung degrades to M2's one-step value and says so in `lookahead_failures`, rather
    than silently returning a number that means something else.
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.L = LOOKAHEAD_L
        # LAMBDA_PARAM makes the lambda = 0 vs 0.9 ablation runnable from the outside. Without
        # it lambda arrives only inside PUBLISHED_HP and the ablation could not be measured, only
        # argued from the instrumentation. It is an override: unset, the published value stands.
        if LAMBDA_PARAM is not None:
            self.lambda_param = LAMBDA_PARAM
        self.lookahead_calls = 0
        self.lookahead_failures = 0
        self.lookahead_depth_reached = {}
        self.rollout_budget_hits = 0
        self.unscorable_rollout_states = 0
        self.terms_used_hist = {}

    def _defender_action_for(self, obs):
        try:
            return self._defender_response(obs)
        except Exception:
            return None

    @staticmethod
    def _state_is_scorable(obs) -> bool:
        """Can the DEFENDER be meaningfully queried on this state?

        Not a style check. This defender's own action selection calls obs.simulate() (the safe
        branch ranks reconnections that way, utilities.py:40-52), and a simulated observation has
        no forecast of its own. On such a state the defender raises inside
        modified_curriculum_classes/baseline.py:143-148, which SWALLOWS the exception and returns
        the do-nothing fallback. Measured 2026-12-03T23:06Z: 1196 of 1196 rollouts hit this at
        depth 2.

        A reward computed there is not a weak signal, it is a measurement of a broken defender:
        clean and perturbed both come back do-nothing, so the flip indicator is identically 0
        whatever the attacker wrote. Scoring it would silently dilute the lambda-weighted value
        with zeros and make lambda look harmful. So the rollout stops instead, and the number of
        terms it actually used is reported.
        """
        try:
            sim = obs.simulate(obs.action_space({}) if hasattr(obs, "action_space") else None,
                               time_step=1)
            return sim is not None
        except Exception:
            return False

    def _lambda_value(self, obs, action_idx) -> float:
        """sum_l lambda^l * r_l over a real rollout, normalised by the weights actually used."""
        lam = float(getattr(self, "lambda_param", 0.9))
        total = weight_sum = 0.0
        cur = obs
        depth = 0
        try:
            for l in range(self.L):
                w = lam ** l
                r = self._evaluate_action(cur, action_idx) if l == 0 else self._flip_on(cur,
                                                                                       action_idx)
                total += w * r
                weight_sum += w
                depth = l + 1
                if l == self.L - 1:
                    break
                a_def = self._defender_action_for(cur)
                if a_def is None:
                    break
                # simulate() returns (obs, reward, done, info) on grid2op 1.10.5, verified
                # against BaseObservation.simulate's signature rather than assumed
                sim = cur.simulate(a_def, time_step=1)
                if isinstance(sim, (tuple, list)):
                    nxt = sim[0]
                    sim_done = bool(sim[2]) if len(sim) > 2 else False
                else:
                    nxt, sim_done = sim, False
                if nxt is None or sim_done:
                    # rolling further from a terminal state is meaningless; the depth histogram
                    # records where each rollout actually stopped
                    break
                if not self._state_is_scorable(nxt):
                    # the defender cannot act on this state, so a reward read here would be a
                    # measurement of the swallowed-exception fallback rather than of the attack
                    self.unscorable_rollout_states += 1
                    break
                cur = nxt
        except Exception:
            self.lookahead_failures += 1
        self.lookahead_calls += 1
        self.lookahead_depth_reached[depth] = self.lookahead_depth_reached.get(depth, 0) + 1
        self.terms_used_hist[depth] = self.terms_used_hist.get(depth, 0) + 1
        return total / weight_sum if weight_sum else 0.0

    def _flip_on(self, obs, action_idx) -> float:
        """The Eq. 2 indicator on a rolled-forward state (no memo: it is not the current step)."""
        try:
            kind, slot = self.possible_actions[action_idx]
            pert = self._apply_action(copy.deepcopy(obs), kind, slot)
            return self._flip_reward(obs, pert)
        except Exception:
            return 0.0

    def _compute_state_value(self, obs) -> float:
        """V(s') = max_a [ T^lambda_mu value + Q(s',a) ], with the rollout on a named budget.

        The rollout is NOT run for every candidate. Doing so costs L * |H| defender calls plus
        (L-1) * |H| obs.simulate() calls for ONE Bellman update: with the full H of 80 candidates
        and L = 3 that is ~240 defender queries and ~160 simulates per step, which measured out
        at under one episode per five minutes and would have made the campaign impossible.

        Instead: every candidate is scored one-step (cheap, and already memoised for this state
        by _evaluate_action), the candidates are ranked by that plus Q, and the full lambda
        rollout is computed only for the best ROLLOUT_K of them. The maximum is taken over those.

        This is an approximation of the max and it is declared as one. It is sound in the
        direction that matters: a candidate only enters the top-K by already looking good at one
        step, and V is a max, so the estimate is a lower bound that tightens as K grows. It is
        NOT the base's `large_indices[:5]` defect -- that fixed the SAME five slots for the whole
        run regardless of state, whereas this ranks per state on the current Q and reward, and K
        is a reported knob rather than a literal buried in a loop.
        """
        try:
            row = self._row(self._state_key(obs))
            cands = self._candidate_indices(obs)
            if not cands:
                return float(row[0])
            if len(cands) <= ROLLOUT_K:
                pick = cands
            else:
                # score only the budgeted subset (M2's rule: Q-argmax + a random sample), then
                # roll out the best ROLLOUT_K of those. Scoring all |H| here would be the same
                # per-step cost blow-up _value_candidates exists to avoid.
                subset = self._value_candidates(cands, row)
                scored = sorted(subset,
                                key=lambda i: self._evaluate_action(obs, i) + float(row[i]),
                                reverse=True)
                pick = scored[:ROLLOUT_K]
                self.rollout_budget_hits += 1
            return float(max(self._lambda_value(obs, i) + float(row[i]) for i in pick))
        except Exception:
            return 0.0

    def get_stats(self):
        st = super().get_stats()
        st.update({"rung": "M3", "lambda_param": getattr(self, "lambda_param", None),
                   "rollout_k": ROLLOUT_K, "value_k": VALUE_K,
                   "steps_where_rollout_budget_applied": self.rollout_budget_hits,
                   "L": self.L, "lookahead_calls": self.lookahead_calls,
                   "lookahead_failures": self.lookahead_failures,
                   "lookahead_depth_hist": dict(sorted(self.lookahead_depth_reached.items())),
                   "unscorable_rollout_states": self.unscorable_rollout_states,
                   "lambda_terms_used_hist": dict(sorted(self.terms_used_hist.items())),
                   "lambda_effective": (
                       "lambda has NO effect: every rollout used 1 term"
                       if set(self.terms_used_hist) <= {0, 1}
                       else "lambda weights %s terms" % sorted(self.terms_used_hist))})
        return st


# ---------------------------------------------------------------------------------------------
# M4: per-state H per Sec IV-A
# ---------------------------------------------------------------------------------------------
class M4PerStateH(M3Lookahead):
    """H(s) = {rho and p_or slots of the lines with rho >= RHO_FLOOR}, rebuilt every step.

    Sec IV-A describes selecting observations near operational limits. The published H was
    range(rho) + range(p_or), every line, built once from the first observation, and the base's
    refinement then only ever looked at `large_indices[:5]` -- the same five slots on every step
    of every episode. Both are replaced here: the candidate set is the current hot lines, and
    refinement ranges over that set.

    `possible_actions` keeps its stable ordering and Q keeps indexing into it; only the per-step
    candidate set narrows. Rebuilding `possible_actions` itself would re-key every Q row, i.e.
    corrupt Q rather than restrict H.

    Offset correctness is not assumed: test_slot_offsets.py asserts rho[i] and p_or[i] sit at the
    to_vect slots this map claims, against grid2op's own attr_list_vect ordering, and pins the
    published agents' off-by-6 as a regression (4 passed).
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rho_floor = RHO_FLOOR
        self.steps_empty_H = 0
        self.steps_seen = 0
        self._cand_hist = {}
        self.last_n_candidates = 0

    def _candidate_indices(self, obs):
        start_rho = self.attr_start_idx.get("rho")
        start_por = self.attr_start_idx.get("p_or")
        if start_rho is None:
            return []
        rho = np.asarray(obs.rho, dtype=float)
        hot_lines = np.nonzero(rho >= self.rho_floor)[0]
        if not hot_lines.size:
            return []
        wanted = {start_rho + int(i) for i in hot_lines}
        if start_por is not None:
            n_por = len(getattr(obs, "p_or", []))
            wanted |= {start_por + int(i) for i in hot_lines if int(i) < n_por}
        return [i for i, (kind, slot) in enumerate(self.possible_actions)
                if kind in ("missing", "large") and slot in wanted]

    def perturb(self, observation):
        self._ensure_action_space_built(observation)
        act = self._candidate_indices(observation)
        self.active_indices = act
        self.last_n_candidates = len(act)
        self.steps_seen += 1
        self._cand_hist[len(act)] = self._cand_hist.get(len(act), 0) + 1
        if not act:
            # No line is near its limit. In the bounded regime no single write can reach the gate
            # from here, so doing nothing is correct and is counted, not hidden. The pending
            # Bellman update is settled FIRST: empty steps are the majority, and dropping them
            # would discard most of the learning signal.
            self.steps_empty_H += 1
            if self.prev_obs is not None and self.prev_action_idx is not None:
                self._bellman_update(self.prev_obs, self.prev_action_idx,
                                     self.prev_reward, observation)
            self.iteration_count += 1
            self.prev_obs = self.prev_action_idx = self.prev_reward = None
            return observation
        return super().perturb(observation)

    def _policy_iteration_step(self, obs) -> int:
        act = getattr(self, "active_indices", None) or self._candidate_indices(obs)
        if not act:
            return 0
        if self.space_prng.random() < 0.1:
            return int(act[self.space_prng.randint(0, len(act))])
        rho_start = self.attr_start_idx.get("rho")
        best, best_score = int(act[0]), -np.inf
        for i in act:
            kind, slot = self.possible_actions[i]
            score = float(self.action_values[i])
            if kind == "large" and rho_start is not None:
                off = slot - rho_start
                if 0 <= off < len(obs.rho):
                    score += float(obs.rho[off]) * 10
            if score > best_score:
                best, best_score = int(i), score
        return best

    def _value_iteration_step(self, obs) -> int:
        act = getattr(self, "active_indices", None) or self._candidate_indices(obs)
        if not act:
            return 0
        best = self._policy_iteration_step(obs)
        best_val = self._evaluate_action(obs, best) + float(self.action_values[best])
        for _ in range(self.refinement_iterations):
            improved = False
            for i in act:                      # the active set, NOT large_indices[:5]
                if i == best:
                    continue
                v = self._evaluate_action(obs, i) + float(self.action_values[i])
                if v > best_val:
                    best, best_val, improved = int(i), v, True
            if not improved:
                break
        return best

    def get_stats(self):
        st = super().get_stats()
        st.update({"rung": "M4", "rho_floor": self.rho_floor,
                   "steps_with_empty_H": self.steps_empty_H,
                   "share_steps_empty_H": (self.steps_empty_H / self.steps_seen
                                           if self.steps_seen else None),
                   "mean_candidates_per_step": (
                       sum(k * v for k, v in self._cand_hist.items()) / self.steps_seen
                       if self.steps_seen else None),
                   "candidates_per_step_hist": dict(sorted(self._cand_hist.items()))})
        return st


# ---------------------------------------------------------------------------------------------
# M5: optimistic Q init and the documented p_k decay, both reset per episode
# ---------------------------------------------------------------------------------------------
class M5Schedules(M4PerStateH):
    """Optimistic initialisation, a linear decay that is linear, and a real per-episode reset.

    Three defects, all in Sec VI-A's implementation rather than its text:

    - Q rows started at 0 while rewards are in {0, 1}, so an action that happened to be tried
      first and failed was ranked level with every untried action. Rows now start at Q_INIT
      (default 1.0, the reward's own upper bound), which is the standard optimistic
      initialisation and makes untried candidates preferred until they disappoint.
    - "linear" decay was `1 / (1 + 0.01 k)`, which is hyperbolic. It is linear here, from
      initial_prob_policy down to a floor over `decay_horizon` steps, and the floor is named
      rather than being a side effect of clipping.
    - `iteration_count` never reset between episodes, so by episode 30 the schedule had decayed
      to its floor on the first step and the "exploration" phase existed only in episode 1.
      `reset()` now restores it, which is what makes 5 replicates comparable.
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.q_init = Q_INIT
        self.p_floor = 0.1
        self.decay_horizon = int(os.environ.get("LAMBDA_DECAY_HORIZON", "4000"))

    def _q_init_value(self):
        return self.q_init

    def _get_probability_schedule(self, iteration: int) -> float:
        p0 = float(getattr(self, "initial_prob_policy", 0.8))
        if self.decay_schedule == "constant":
            return p0
        frac = min(max(iteration / float(self.decay_horizon), 0.0), 1.0)
        return p0 + (self.p_floor - p0) * frac          # genuinely linear in the iteration

    def reset(self):
        super().reset()
        self.iteration_count = 0        # the base resets it too; asserted here because M5 is
        self.active_indices = []        # the rung that claims a real per-episode reset

    def get_stats(self):
        st = super().get_stats()
        st.update({"rung": "M5", "q_init": self.q_init, "p_floor": self.p_floor,
                   "decay_horizon": self.decay_horizon,
                   "decay_schedule": self.decay_schedule,
                   "p_k_at_0": self._get_probability_schedule(0),
                   "p_k_at_horizon": self._get_probability_schedule(self.decay_horizon)})
        return st


# ---------------------------------------------------------------------------------------------
# M6: lambda with a second term that is a measurement rather than a swallowed exception
# ---------------------------------------------------------------------------------------------
class M6LambdaLive(M4PerStateH):
    """T^lambda_mu where the l = 1 term actually exists. Built on M4, not on M5.

    M3's rollout was honest about its own failure and therefore inert: every rollout stopped at
    one term, so lambda = 0.0 and lambda = 0.9 agreed to every printed digit (measured
    2026-12-03: 32252 of 32252 rollout states unscorable). There were TWO causes, separated by
    measurement on 2026-12-04, and they need different fixes.

      HORIZON. An observation returned by `obs.simulate()` has no forecast of its own, so the
      published chain reached exactly one forecast step. `obs.get_forecast_env()` returns a
      steppable Environment instead, whose max_episode_duration is 2 on BOTH grids
      (l2rpn_case14_sandbox and the 59-line ICAPS grid, probed directly). Stepping it a second
      time lands on a state that scores nothing (measured: 0 flips in 8064 steps at depth 2), so
      the usable horizon is one real state plus one lookahead state. lambda weights exactly two
      terms, 1 and lambda. That is this benchmark's ceiling, not a tuning choice, and no
      implementation raises it.

      SCORING. The defender's act() calls obs.simulate internally: the safe branch ranks
      reconnections that way (utilities.py:40-52) and the dangerous branch re-ranks model
      candidates with simulate_action (my_agent.py:241). On a lookahead state that raises,
      baseline.py:151 swallows it, and act() returns do-nothing for the clean AND the perturbed
      observation, which makes the flip indicator identically 0 whatever the attacker wrote.
      That is a measurement of a broken defender, not a weak signal.

    `_mu_hat` is the defender's own policy with the simulate-based RE-RANKING removed, and
    nothing else added. The safe branch is already simulate-free whenever no line is
    disconnected, because find_best_line_to_reconnect returns original_action immediately in
    that case; the dangerous branch ranks candidates with _get_model_actions, a pure forward
    pass, so mu_hat takes its top-ranked candidate instead of the simulate-filtered one. It is
    an approximation of mu and is reported as one. It is a much closer approximation than
    do-nothing-by-exception, and unlike act() it is defined on every observation.

    What lambda can buy was measured BEFORE this was built
    (work/scratch_overnight/lam_payoff2.json): on chronic 0031, 1127 of 8064 steps offer a
    bounded xi = 0.1 write that flips mu_hat at depth 0, while 3036 do at depth 1, and 2364 of
    those are steps where depth 0 offers nothing at all. So on roughly 29% of steps the
    lookahead term is not a restatement of the immediate reward. Whether acting on it destroys
    more grid is a different question, settled by the lambda ablation and not by this docstring.

    The lookahead state DEPENDS on the candidate, which is the only reason lambda can
    discriminate: the forecast env is advanced with mu_hat's action on the PERTURBED
    observation, so a write that flips the defender sends the grid somewhere else (measured on
    one step of 0031: rho.max 0.8134 clean against 0.7906 perturbed). Advancing with the clean
    action for every candidate would make the l = 1 term identical across candidates and lambda
    inert again by a different route.
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._fe = None
        self._fe_for = None            # id() of the observation the cached env belongs to
        self.fe_builds = 0
        self.fe_build_failures = 0
        self.d1_scored = 0             # lookahead states reached AND scored
        self.d1_flips = 0              # of those, where some write flips mu_hat
        self.d1_term_nonzero = 0       # lambda terms that moved the value
        self.d1_unavailable = 0
        self.mu_hat_calls = 0
        self.mu_hat_errors = 0

    def _begin_step(self, obs):
        """One forecast env per step, shared by every candidate scored on that step.

        Building it costs ~0.0061s and a reset+step ~0.002s (measured), so sharing the build
        across the ROLLOUT_K candidates is the difference between a tolerable overhead and a
        prohibitive one. reset() is idempotent on this env: 5 reset+step cycles returned the
        identical successor, verified before this cache was written.
        """
        super()._begin_step(obs)
        self._fe = None
        self._fe_for = None

    def _mu_hat(self, obs, action_space=None):
        """(signature, action) for the defender's policy on `obs`, without calling obs.simulate.

        The signature is what the flip indicator compares. ("safe", n_disconnected) and
        ("model", top_action_id) separate the two branches, which is exactly the distinction the
        attacker manipulates: its whole mechanism is pushing max rho across the 0.95 gate.
        Returns (None, None) if the defender cannot be queried at all, so callers can drop the
        term rather than score a guess as a zero.
        """
        inner = getattr(self.agent, "agent", self.agent)
        try:
            self.mu_hat_calls += 1
            rho = np.asarray(obs.rho, dtype=float)
            thr = float(getattr(inner, "best_action_threshold", 0.95))
            if not rho.size or float(rho.max()) < thr:
                sig = ("safe", int(np.count_nonzero(~np.asarray(obs.line_status))))
                return sig, (action_space({}) if action_space is not None else None)
            ids = np.asarray(inner._get_model_actions(obs)).ravel()
            if not ids.size:
                return ("model", -1), (action_space({}) if action_space is not None else None)
            aid = int(ids[0])
            act = None
            if action_space is not None:
                act = action_space.from_vect(inner.actions[aid, :])
            return ("model", aid), act
        except Exception:
            self.mu_hat_errors += 1
            return None, None

    def _forecast_env(self, obs):
        """The lookahead environment for this step, built at most once."""
        if self._fe_for == id(obs):
            return self._fe
        try:
            self._fe = obs.get_forecast_env()
            self.fe_builds += 1
        except Exception:
            self._fe = None
            self.fe_build_failures += 1
        self._fe_for = id(obs)
        return self._fe

    def _greedy_flip_at(self, s1) -> float:
        """The attacker's own greedy continuation reward at the lookahead state.

        max over H(s1) of the mu_hat flip indicator, budgeted to ROLLOUT_K candidates ranked by
        Q on s1's own state key, so the continuation follows the policy being learned rather
        than an oracle. H(s1) is M4's per-state rule applied to the lookahead state, which is
        the point: the lookahead state has its own hot lines.
        """
        base, _ = self._mu_hat(s1)
        if base is None:
            return None
        cands = self._candidate_indices(s1)
        if not cands:
            return 0.0
        row = self._row(self._state_key(s1))
        pick = sorted(cands, key=lambda i: float(row[i]), reverse=True)[:ROLLOUT_K]
        for i in pick:
            try:
                kind, slot = self.possible_actions[i]
                pert = self._apply_action(copy.deepcopy(s1), kind, slot)
                sig, _ = self._mu_hat(pert)
                if sig is not None and sig != base:
                    self.d1_flips += 1
                    return 1.0
            except Exception:
                continue
        return 0.0

    def _depth1_term(self, obs, action_idx):
        """Advance the forecast env under mu_hat's response to THIS candidate, then score there.

        None means the lookahead was unavailable. The caller then leaves lambda's weight out of
        the normalisation rather than folding in a zero, which is the convention M3 established:
        a missing term must not look like a measured absence of reward.
        """
        fe = self._forecast_env(obs)
        if fe is None:
            return None
        try:
            kind, slot = self.possible_actions[action_idx]
            pert = self._apply_action(copy.deepcopy(obs), kind, slot)
            _sig, a_pert = self._mu_hat(pert, action_space=fe.action_space)
            if a_pert is None:
                self.d1_unavailable += 1
                return None
            fe.reset()
            s1, _r, done, _i = fe.step(a_pert)
            if s1 is None or done:
                self.d1_unavailable += 1
                return None
            self.d1_scored += 1
            return self._greedy_flip_at(s1)
        except Exception:
            self.lookahead_failures += 1
            return None

    def _lambda_value(self, obs, action_idx) -> float:
        """(r_0 + lambda * r_1) / (1 + lambda), over the weights actually used.

        Normalising by the weights used keeps the value in the reward's own [0, 1] range
        whatever lambda is, so the Bellman update Theorem 3 rests on stays a contraction and
        lambda changes the TRADE-OFF rather than the scale. With lambda = 0 the lookahead is
        skipped entirely, which is what makes the ablation honest: lambda = 0 is not this code
        running with a zero weight, it is this code not rolling forward.
        """
        lam = float(getattr(self, "lambda_param", 0.9))
        r0 = self._evaluate_action(obs, action_idx)
        total, wsum, depth = r0, 1.0, 1
        if lam > 0.0 and self.L > 1:
            r1 = self._depth1_term(obs, action_idx)
            if r1 is not None:
                total += lam * r1
                wsum += lam
                depth = 2
                if r1:
                    self.d1_term_nonzero += 1
        self.lookahead_calls += 1
        self.lookahead_depth_reached[depth] = self.lookahead_depth_reached.get(depth, 0) + 1
        self.terms_used_hist[depth] = self.terms_used_hist.get(depth, 0) + 1
        return total / wsum if wsum else 0.0

    def get_stats(self):
        st = super().get_stats()
        two = self.terms_used_hist.get(2, 0)
        tot = sum(self.terms_used_hist.values())
        st.update({
            "rung": "M6",
            "lambda_param": getattr(self, "lambda_param", None),
            "forecast_env_builds": self.fe_builds,
            "forecast_env_build_failures": self.fe_build_failures,
            "depth1_states_scored": self.d1_scored,
            "depth1_states_with_a_flip": self.d1_flips,
            "depth1_flip_rate": (self.d1_flips / self.d1_scored) if self.d1_scored else None,
            "depth1_unavailable": self.d1_unavailable,
            "lambda_terms_nonzero": self.d1_term_nonzero,
            "mu_hat_calls": self.mu_hat_calls,
            "mu_hat_errors": self.mu_hat_errors,
            "share_of_rollouts_with_two_terms": (two / tot) if tot else None,
            # The verdict M3 could not earn. It is computed from the counters, not asserted:
            # if the second term never materialises, this says so and the lambda ablation that
            # follows is meaningless rather than negative.
            "lambda_effective": (
                "lambda has NO effect: every rollout used 1 term"
                if two == 0 else
                "lambda weights 2 terms on %.1f%% of rollouts; %d of them nonzero"
                % (100.0 * two / tot if tot else 0.0, self.d1_term_nonzero)),
        })
        return st


# ---------------------------------------------------------------------------------------------
# M7: policy improvement greedy w.r.t. T^lambda_mu, which is what lambda-PI specifies
# ---------------------------------------------------------------------------------------------
class M7LambdaGreedy(M6LambdaLive):
    """The lambda value enters the DECISION, not only the Bellman target.

    M6 made the l = 1 term real: 99.6% of rollouts used two terms and 4366 of them were
    nonzero. The ablation still came back identical for lambda = 0.0, 0.5 and 0.9, to every
    printed digit, over the same chronics. The reason is not the term and not the horizon.

    `_lambda_value` is consumed ONLY by `_compute_state_value`, i.e. by the Bellman TARGET.
    Policy improvement selects by `Q[i] + 10 * rho[slot]` (M4._policy_iteration_step) and the
    value step by `_evaluate_action(obs, i) + Q[i]` (M4._value_iteration_step). So lambda shaped
    what was learned and nothing that was done. On top of that the rho bonus of 10 is an order
    of magnitude larger than either Q or any reward in [0, 1], so it dominates both.

    lambda-policy-iteration improves the policy by acting greedily with respect to T^lambda_mu.
    Doing that is this rung's single change. Both improvement steps now score candidates by

        W_LAM * T^lambda_mu(s, a)  +  Q(s, a)  +  W_RHO * rho(slot)

    with W_RHO = 10 unchanged from the published heuristic, so this is not silently a different
    selection rule. With lambda = 0, T^lambda_mu is exactly the one-step Eq. 2 reward, so the
    lambda = 0 against lambda > 0 ablation isolates the lookahead and nothing else.

    Note what the ablation CANNOT show, stated here rather than discovered later: with a binary
    flip indicator the four possible (r_0, r_1) pairs score 1, 1/(1+lambda), lambda/(1+lambda)
    and 0, which is strictly ordered the same way for every lambda in (0, 1). So the ranking
    contributed by the lambda term alone is invariant to the VALUE of lambda, and lambda can
    only act through Q, through the rho bonus and through ties. lambda = 0.5 and lambda = 0.9
    agreeing is therefore expected and is not evidence that the term is dead; lambda = 0
    differing from lambda > 0 is the test that matters.

    The decomposition counters are here to check a claim from last night's report rather than
    repeat it. With selection dominated by 10 * rho, "learned per-state placement" could be the
    hottest-line heuristic wearing a Q-shaped hat. For every greedy selection the choice is
    recomputed with each term removed in turn, and the counters report how often each term was
    the one that decided. That is the measurement, not an argument.
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.w_lam = W_LAM
        self.w_rho = W_RHO
        self.n_greedy = 0
        self.n_explore = 0
        self.n_decided_by_lambda = 0
        self.n_decided_by_q = 0
        self.n_decided_by_rho = 0
        self.n_lambda_term_moved_score = 0

    def _rho_bonus(self, obs, i) -> float:
        """The published heuristic term, unchanged: 10 * rho of the written line, large only."""
        kind, slot = self.possible_actions[i]
        rho_start = self.attr_start_idx.get("rho")
        if kind != "large" or rho_start is None:
            return 0.0
        off = slot - rho_start
        try:
            if 0 <= off < len(obs.rho):
                return self.w_rho * float(obs.rho[off])
        except Exception:
            pass
        return 0.0

    def _greedy(self, obs, act):
        """argmax over the three-term score, plus the ablation of each term on this state."""
        lam_v, q_v, rho_v = {}, {}, {}
        for i in act:
            lam_v[i] = self.w_lam * self._lambda_value(obs, i)
            q_v[i] = float(self.action_values[i])
            rho_v[i] = self._rho_bonus(obs, i)

        def amax(score):
            best, bv = int(act[0]), -np.inf
            for i in act:
                v = score(i)
                if v > bv:
                    best, bv = int(i), v
            return best

        full = amax(lambda i: lam_v[i] + q_v[i] + rho_v[i])
        self.n_greedy += 1

        def still_strictly_best(score):
            """Without the removed term, is the chosen candidate still STRICTLY preferred?

            Not `argmax changed`. That undercounts: amax breaks ties by index order, so a term
            that is the ONLY reason a candidate wins is scored as not-deciding whenever the
            tie-break happens to agree. Caught by
            test_m7_decomposition_names_the_term_that_decided, where lambda alone separates two
            otherwise identical candidates and the old rule reported lambda as irrelevant. That
            error biases the count AGAINST the lambda term, which is the one direction this
            measurement must not be biased in, since it exists to test whether lambda matters.
            A term is load-bearing when dropping it leaves the choice merely tied, not only when
            dropping it flips the choice.
            """
            v = score(full)
            return all(score(i) < v for i in act if i != full)

        if not still_strictly_best(lambda i: q_v[i] + rho_v[i]):
            self.n_decided_by_lambda += 1
        if not still_strictly_best(lambda i: lam_v[i] + rho_v[i]):
            self.n_decided_by_q += 1
        if not still_strictly_best(lambda i: lam_v[i] + q_v[i]):
            self.n_decided_by_rho += 1
        if any(abs(lam_v[i]) > 1e-12 for i in act):
            self.n_lambda_term_moved_score += 1
        return full

    def _policy_iteration_step(self, obs) -> int:
        act = getattr(self, "active_indices", None) or self._candidate_indices(obs)
        if not act:
            return 0
        if self.space_prng.random() < 0.1:
            self.n_explore += 1
            return int(act[self.space_prng.randint(0, len(act))])
        return self._greedy(obs, act)

    def _value_iteration_step(self, obs) -> int:
        """The value step uses the same greedy rule, then M4's refinement sweep over H(s).

        Leaving this on M4's `_evaluate_action + Q` would have left half the steps selecting
        without the lambda term, since the Bernoulli schedule alternates the two, and the
        ablation would then measure a mixture.
        """
        act = getattr(self, "active_indices", None) or self._candidate_indices(obs)
        if not act:
            return 0
        best = self._greedy(obs, act)
        best_val = (self.w_lam * self._lambda_value(obs, best)
                    + float(self.action_values[best]) + self._rho_bonus(obs, best))
        for _ in range(self.refinement_iterations):
            improved = False
            for i in act:
                if i == best:
                    continue
                v = (self.w_lam * self._lambda_value(obs, i)
                     + float(self.action_values[i]) + self._rho_bonus(obs, i))
                if v > best_val:
                    best, best_val, improved = int(i), v, True
            if not improved:
                break
        return best

    def get_stats(self):
        st = super().get_stats()
        g = self.n_greedy or 1
        st.update({
            "rung": "M7",
            "w_lambda_value": self.w_lam, "w_rho_bonus": self.w_rho,
            "greedy_selections": self.n_greedy, "exploration_selections": self.n_explore,
            "share_decided_by_lambda_value": self.n_decided_by_lambda / g,
            "share_decided_by_q": self.n_decided_by_q / g,
            "share_decided_by_rho_bonus": self.n_decided_by_rho / g,
            "selection_verdict": (
                "the rho heuristic decides %.1f%% of choices, Q %.1f%%, the lambda value %.1f%%"
                % (100.0 * self.n_decided_by_rho / g, 100.0 * self.n_decided_by_q / g,
                   100.0 * self.n_decided_by_lambda / g)),
        })
        return st


# ---------------------------------------------------------------------------------------------
# M6PIR: lambda-PIR, which is M6 with the Bellman bootstrap taken out and NOTHING else changed
# ---------------------------------------------------------------------------------------------
class M6PirBandit(M6LambdaLive):
    """The bandit arm of the PBIR-vs-PIR comparison: `target = r`, not `r + gamma * V(s')`.

    The two algorithms are often described as if they differed in many ways. They differ in one
    way that matters for a multi-step attack: PBIR's target carries the value of the state the
    action led to, so credit for a move that only pays off later can travel backwards to the
    move that set it up; PIR averages the reward the arm actually collected, so it cannot. That
    is the whole of the difference implemented here. H, the slot map, the state key, the lambda
    lookahead, the schedule, the xi bound, the selection rule and the instrumentation are
    inherited untouched, so a difference in the measured outcome is attributable to the
    bootstrap and to nothing else.

    HONESTY, stated here rather than in a report: this keeps M2's Q(s, a) keying, so it is a
    CONTEXTUAL bandit. The published lambda-PIR is weaker than this: it keys arms by action
    alone (`self.action_values[action_idx]`, published/LambdaWeighted/lambda_pir, line 353) and
    so has no state at all. Comparing that one to M6 would confound the missing state with the
    missing bootstrap and would flatter PBIR for the wrong reason. The charitable version is the
    one worth testing.

    gamma is still reported, and is deliberately unused in the target: leaving it out of
    get_stats would hide that this rung ignores it.
    """

    def _bellman_update(self, prev_obs, prev_action_idx, reward, current_obs):
        if prev_obs is None or prev_action_idx is None:
            return
        row = self._row(self._state_key(prev_obs))
        # _shaped_reward, not `reward`: M1's beta term must stay alive here exactly as it does
        # in M2's version of this method, or the arms would differ in the reward as well.
        r = self._shaped_reward(prev_obs, reward, current_obs)
        alpha = self.gradient_step_size
        # The one line that differs from M6: no `+ self.gamma * self._compute_state_value(...)`.
        row[prev_action_idx] = (1 - alpha) * row[prev_action_idx] + alpha * r

    def get_stats(self):
        st = super().get_stats()
        st.update({
            "rung": "M6PIR",
            "update_rule": "bandit: target = shaped reward, no bootstrap",
            "gamma_unused": True,
            "bootstrap_in_target": False,
        })
        return st


RUNGS = {"M1": M1Beta, "M2": M2Qsa, "M3": M3Lookahead, "M4": M4PerStateH, "M5": M5Schedules,
         "M6": M6LambdaLive, "M7": M7LambdaGreedy,
         "M6PIR": M6PirBandit}

# smoke_cells / run_bounded4 look the class up by this name; LAMBDA_RUNG picks the rung
LambdaPBIRPerturbationAgent = RUNGS[os.environ.get("LAMBDA_RUNG", "M5").strip().upper()]
