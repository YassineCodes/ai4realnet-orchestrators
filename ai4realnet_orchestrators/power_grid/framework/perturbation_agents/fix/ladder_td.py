"""M8: the ladder's M4 with lambda as the trace decay of a TD(lambda) update.

WHY A NEW RUNG. On M4 lambda reaches only the Bellman target through a two-term obs.simulate
rollout, and lambda = 0, 0.9 and 0.99 came back identical in every digit. M7 put that rollout
into the decision and was worse. Both used lambda to weight an IMMEDIATE-flip lookahead, and the
campaign measured that there is nothing there to weight: 0 of 10810 writes paid off only later.

What IS delayed on this benchmark is the outcome the destruction KPIs measure. A grid dies many
steps after the writes that set it up (every recorded kill is a multi-flip kill), and M4 never
credits it at all:

  1. reset() dropped the pending transition, so the terminal step was never learned from and a
     game over was worth exactly as much as a flip-free step.
  2. On a step with an empty H, M4 settled the pending update against a state whose value is a
     Q entry nothing ever writes (row[0]), then cleared the pending transition. Value therefore
     never crossed a gap between two hot streaks: the chain was cut at 61% of all steps.
  3. Credit moved one state per visit (TD(0), alpha = 0.05).

M8 changes those three things and nothing else. Selection, H(s), the state key, the Eq. 2
reward with its beta term, the Bernoulli policy/value schedule and the xi bound are M4's.

  1. A game over is a terminal reward equal to the discounted number of steps the grid would
     still have run, (1 - gamma^remaining) / (1 - gamma). Same unit as the flip indicator (one
     per step), no free weight: killing the grid is worth what flipping the defender on every
     remaining step would have been. The attacker learns of it the only way it can, from the
     episode ending before the chronic does (obs.current_step against obs.max_step).
  2. An empty-H step is a decision with one legal action, do-nothing, so its value is learned
     in Q(s, do_nothing) and value flows across the gap.
  3. The update is TD(lambda) with replacing traces: every TD error is applied to all recently
     visited (state, action) pairs, weighted by (gamma * lambda)^age. This is the standard
     sampled form of lambda-policy iteration (Bertsekas and Tsitsiklis 1996, Sec. 2.3 and 5.3):
     lambda = 0 is the one-step value-iteration backup, lambda = 1 the full-return
     policy-evaluation backup.

With lambda = 0 the trace holds one entry and the update is M4's own arithmetic, so the
lambda = 0 arm differs from M4 by changes 1 and 2 only.

The rollout lookahead of M3 is kept as it is (one usable term on this environment), so nothing
here depends on obs.simulate depth.
"""
import copy
import os

import numpy as np

# ladder.py resolves LAMBDA_RUNG against its own table at import time and does not know M8,
# so it is imported with the variable masked and the caller's value is put back afterwards.
_RUNG = os.environ.get("LAMBDA_RUNG", "M8").strip().upper()
os.environ["LAMBDA_RUNG"] = "M4"
try:
    from perturbation_agents.fix import ladder as _ladder
finally:
    os.environ["LAMBDA_RUNG"] = _RUNG
M4PerStateH = _ladder.M4PerStateH

TRACE_FLOOR = 1e-4


class _RhoOnly:
    """What a do-nothing transition needs to remember of its state: the line loadings."""

    def __init__(self, rho):
        self.rho = np.array(rho, dtype=float)


class M8TDLambda(M4PerStateH):
    """M4 + terminal kill credit + learned gap values + TD(lambda) traces."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.traces = {}
        self._last_step = None          # (current_step, max_step) of the last observation seen
        self.n_terminal_updates = 0
        self.n_deaths_seen = 0
        self.sum_kill_reward = 0.0
        self.max_trace_len = 0
        self.kill_credit = os.environ.get("LAMBDA_KILL_CREDIT", "1") != "0"

    # ---------------------------------------------------------------- the TD(lambda) update
    def _td_apply(self, key, action_idx, target):
        row = self._row(key)
        delta = float(target) - float(row[action_idx])
        self.traces[(key, action_idx)] = 1.0                      # replacing trace
        alpha = self.gradient_step_size
        decay = self.gamma * float(getattr(self, "lambda_param", 0.0))
        dead = []
        for (k, i), e in self.traces.items():
            self._row(k)[i] += alpha * delta * e
            e *= decay
            if e < TRACE_FLOOR:
                dead.append((k, i))
            else:
                self.traces[(k, i)] = e
        for ki in dead:
            del self.traces[ki]
        if len(self.traces) > self.max_trace_len:
            self.max_trace_len = len(self.traces)

    def _bellman_update(self, prev_obs, prev_action_idx, reward, current_obs):
        if prev_obs is None or prev_action_idx is None:
            return
        r = self._shaped_reward(prev_obs, reward, current_obs)
        target = r + self.gamma * self._compute_state_value(current_obs)
        self._td_apply(self._state_key(prev_obs), prev_action_idx, target)

    def _terminal_update(self):
        """Settle the last transition of an episode. Called from reset()."""
        if self.prev_obs is None or self.prev_action_idx is None or self._last_step is None:
            return
        cur, mx = self._last_step
        remaining = max(int(mx) - int(cur) - 1, 0)
        kill = 0.0
        # Measured on l2rpn_case14_sandbox: the last observation an attacker sees in a chronic
        # that ran to its end reads current_step = max_step - 2, so one step of slack is not a
        # death. A grid that fails on the very last step is missed, which costs a reward of ~1.
        if remaining >= 2:
            self.n_deaths_seen += 1
            if self.kill_credit:
                kill = (1.0 - self.gamma ** remaining) / (1.0 - self.gamma)
                self.sum_kill_reward += kill
        # terminal: no successor, so the target is the reward alone
        self._td_apply(self._state_key(self.prev_obs), self.prev_action_idx,
                       float(self.prev_reward or 0.0) + kill)
        self.n_terminal_updates += 1

    # ---------------------------------------------------------------------------- the step
    def perturb(self, observation):
        self._ensure_action_space_built(observation)
        self._last_step = (int(getattr(observation, "current_step", 0)),
                           int(getattr(observation, "max_step", 0)))
        act = self._candidate_indices(observation)
        if act:
            return super().perturb(observation)
        # Empty H: the only legal action is do-nothing. Same bookkeeping as M4, but the
        # transition is kept, so the value of this state is learned and the chain is not cut.
        self.active_indices = act
        self.last_n_candidates = 0
        self.steps_seen += 1
        self._cand_hist[0] = self._cand_hist.get(0, 0) + 1
        self.steps_empty_H += 1
        if self.prev_obs is not None and self.prev_action_idx is not None:
            self._bellman_update(self.prev_obs, self.prev_action_idx,
                                 self.prev_reward, observation)
        self.iteration_count += 1
        self.prev_obs = _RhoOnly(observation.rho)
        self.prev_action_idx = 0
        self.prev_reward = 0.0
        return observation

    def reset(self):
        self._terminal_update()
        self.traces = {}
        self._last_step = None
        super().reset()

    def get_stats(self):
        st = super().get_stats()
        st.update({"rung": "M8", "lambda_param": getattr(self, "lambda_param", None),
                   "lambda_role": "trace decay of TD(lambda), replacing traces",
                   "kill_credit": self.kill_credit,
                   "terminal_updates": self.n_terminal_updates,
                   "deaths_seen_by_attacker": self.n_deaths_seen,
                   "mean_kill_reward": (self.sum_kill_reward / self.n_deaths_seen
                                        if self.n_deaths_seen else None),
                   "max_trace_len": self.max_trace_len,
                   "max_abs_q": (float(max(np.abs(r).max() for r in self.q_table.values()))
                                 if self.q_table else 0.0)})
        return st


class M8PirNoBootstrap(M8TDLambda):
    """The PIR-type arm: M8 with the bootstrap term removed and nothing else changed.

    Same relation as M6PIR to M6. Without V(s') a TD error carries only the reward of its own
    step, so the kill credit reaches earlier writes through the trace alone.
    """

    def _bellman_update(self, prev_obs, prev_action_idx, reward, current_obs):
        if prev_obs is None or prev_action_idx is None:
            return
        self._td_apply(self._state_key(prev_obs), prev_action_idx,
                       self._shaped_reward(prev_obs, reward, current_obs))

    def get_stats(self):
        st = super().get_stats()
        st["rung"] = "M8PIR"
        return st


class M9HoldFire(M8TDLambda):
    """M8 with one more choice on a hot step: write nothing.

    M4 and M8 always write when H(s) is not empty, so all the value table can decide is WHICH
    slot. Whether to act at all is the decision a delayed outcome bears on most: a flip that
    makes the defender take a corrective action can keep the grid alive, and holding fire on
    that step is then the stronger attack. Do-nothing scores 0 on the flip indicator, so it is
    chosen only where its learned value exceeds a flip plus what follows it.
    """

    def _candidate_indices(self, obs):
        hot = super()._candidate_indices(obs)
        return ([0] + hot) if hot else hot

    def get_stats(self):
        st = super().get_stats()
        st["rung"] = "M9"
        hist = getattr(self, "action_history", [])
        st["share_hot_steps_held_in_last_episode"] = (
            sum(1 for i in hist if i == 0) / len(hist) if hist else None)
        return st


class M10MultiSlot(M8TDLambda):
    """M8 with two more actions on a hot step: move EVERY hot line's loading, down or up.

    Measured on Sandbox chronics 0200-0207 (flip_probe.py, 2026-12-06). PPO, projected into the
    same xi ball, leaves no grid alive, and all 844 of its flips are of one kind: a true
    loading at or above the defender's 0.95 gate shown below it, so the defender does nothing
    while a line overloads. It gets there by lowering 9 loadings at once. M4 and M8 write one
    slot, so they can hide an overload only while a single line is over the gate; 2953 of
    M4's 3192 flips were the other kind, an action induced on a safe grid.

    The two actions are inside the same bound as every other write (each loading moves by at
    most xi) and are offered next to the single-slot ones. Which is played is learned: both
    score on the flip indicator like any candidate, and the kill credit decides between them.
    """

    MULTI = ("lower_hot", "raise_hot")

    def _build_action_space(self, sample_obs):
        super()._build_action_space(sample_obs)
        self._multi = []
        for kind in self.MULTI:
            self.possible_actions.append((kind, 0))
            self._multi.append(len(self.possible_actions) - 1)

    def _candidate_indices(self, obs):
        hot = super()._candidate_indices(obs)
        return (hot + self._multi) if hot else hot

    def _apply_action(self, obs, action_type, action_param):
        if action_type not in self.MULTI:
            return super()._apply_action(obs, action_type, action_param)
        single = "missing" if action_type == "lower_hot" else "large"
        start = self.attr_start_idx["rho"]
        for line in np.nonzero(np.asarray(obs.rho, dtype=float) >= self.rho_floor)[0]:
            obs = super()._apply_action(obs, single, start + int(line))
        return obs

    def get_stats(self):
        hist = self.action_history
        self.action_history = [i for i in hist if i not in self._multi]   # base counts by kind
        try:
            st = super().get_stats()
        finally:
            self.action_history = hist
        st["rung"] = "M10"
        last = hist[-100:]
        for kind, i in zip(self.MULTI, self._multi):
            st["action_counts"][kind] = sum(1 for a in last if a == i)
        return st


class M11HarmSigned(M10MultiSlot):
    """M10 (multi-slot writes) + hold-fire + a harm-signed flip reward.

    Measured on Sandbox 0200-0207 (flip_probe.py, 2026-12-06). PPO, the strongest baseline,
    leaves no grid alive and every one of its defender-flips is of ONE kind: a line truly at or
    above the 0.95 gate shown below it, so the defender idles while the line overloads. M4/M8/M10
    do the opposite: 93-95% of their flips INDUCE an action on a grid that was safe. That is the
    weak flip, and they make it because the reward (M1 Eq. 2) scores ANY change of the defender's
    action as 1.0 -- inducing and suppressing are paid the same, and inducing is available on
    almost every step while suppressing needs a real overload to hide.

    M11 signs that reward by harm, using only what is known at decision time (the defender's
    action on the clean obs, which M1 already computes, and on the perturbed obs):

      clean action == perturbed action        -> 0   (no flip)
      clean action was do-nothing (gate shut) -> 0   (we only INDUCED a needless action)
      clean action was to ACT (gate open)     -> 1   (we SUPPRESSED or MISDIRECTED a needed one)

    Nothing about placement or the hiding mechanism is hand-coded: the agent is told only that
    stopping a NEEDED correction is what counts, and it discovers for itself, through the M10
    multi-slot actions, that lowering every hot line is how a multi-line overload is hidden. The
    beta term and the terminal kill credit are M8's and still measured on the environment's own
    observations, so the reward remains ungameable by writing a large number.

    Hold-fire: do-nothing is offered on every hot step (as in M9), because once inducing pays 0
    the agent must be able to keep its budget for the steps where a real overload can be hidden,
    rather than being forced to write something that only induces.
    """

    def _candidate_indices(self, obs):
        cand = super()._candidate_indices(obs)          # M10: hot singles + multi-slot pair
        return ([0] + cand) if cand else cand

    def _flip_reward(self, obs_clean, obs_perturbed) -> float:
        try:
            clean = self._clean_action_vect(obs_clean)
            pert = self._defender_response(obs_perturbed).to_vect()
            if np.array_equal(clean, pert):
                return 0.0
            dn = self._do_nothing_vect()
            clean_was_act = (dn is False) or (not np.array_equal(clean, dn))
            return 1.0 if clean_was_act else 0.0
        except Exception:
            return 0.0

    def get_stats(self):
        st = super().get_stats()
        st["rung"] = "M11"
        return st


class M12GreedyHide(M11HarmSigned):
    """M11 that never declines a hide it already found.

    flip_probe (2026-12-06, held-out chronics 0200-0207): M11 reaches 0% grid survival but hides
    the over-gate loading on only 74-81% of the 1.9% of steps where the defender actually wants to
    act; PPO/SAC hide ~100% and kill ~24% faster (1388 vs 1820 steps). Every gate-open step M11
    fails to hide is a step the defender corrects and the grid lives longer, which is the whole of
    its remaining gap to SAC on reward-drop (77 vs 82%) and kill-speed.

    The misses are not a reward or a capability gap: M11's multi-slot action CAN hide multi-line
    overloads (it writes 3.8 slots on the ones it does hide, and single writes cannot). They are a
    SELECTION gap -- the learned value table sometimes ranks another candidate above one that
    would drive the defender back to do-nothing.

    M12 keeps M11's learned selection for every step where no full hide exists, and for the choice
    among non-hiding actions, but when at least one candidate returns the defender to do-nothing on
    a real overload it plays the one that pushes the shown max loading furthest below the gate.
    Nothing about WHICH slots or how many is hand-coded: the hiding candidates are M10's own
    multi-slot and single-slot writes, discovered from H(s); the rule only forbids leaving a found
    hide unplayed on the rare step where one exists. xi, the harm-signed reward, the kill credit
    and the TD(lambda) value learning are all M11's, and the override fires only when the clean
    defender is not already idle (1.9% of steps), so learning everywhere else is unchanged.
    """

    def _best_hide_index(self, obs):
        """Index of the candidate that returns the defender to do-nothing with the lowest shown
        max loading, or None if the gate is shut or no candidate achieves it."""
        try:
            clean = self._clean_action_vect(obs)
            dn = self._do_nothing_vect()
            if dn is False or np.array_equal(clean, dn):
                return None                       # defender already idle: nothing to suppress
            act = getattr(self, "active_indices", None) or self._candidate_indices(obs)
            best_i, best_shown = None, np.inf
            for i in act:
                kind, slot = self.possible_actions[i]
                if kind == "do_nothing":
                    continue
                test = self._apply_action(copy.deepcopy(obs), kind, slot)
                if np.array_equal(self._defender_response(test).to_vect(), dn):
                    shown = float(np.max(np.asarray(test.rho, dtype=float)))
                    if shown < best_shown:
                        best_i, best_shown = int(i), shown
            return best_i
        except Exception:
            return None

    def _policy_iteration_step(self, obs) -> int:
        h = self._best_hide_index(obs)
        return h if h is not None else super()._policy_iteration_step(obs)

    def _value_iteration_step(self, obs) -> int:
        h = self._best_hide_index(obs)
        return h if h is not None else super()._value_iteration_step(obs)

    def get_stats(self):
        st = super().get_stats()
        st["rung"] = "M12"
        return st


class M13DamageReward(M11HarmSigned):
    """Defender-agnostic reward: the REAL one-step grid damage the defender's perturbed action
    causes, measured by the environment itself. Fully learned, no hand-coded rule.

    WHY THIS REPLACES M11/M12. M11's harm-signed reward and M12's greedy-hide rule both encode
    knowledge of CurriculumAgent: that its safe default is do-nothing (M11) and that it decides on
    a 0.95 line-loading gate (M12). The framework's goal is for every attacker to adapt to ANY
    defender -- multi-objective, expert, others not yet delivered -- so the attacker must know only
    two generic things: what action the defender takes on an observation, and what that action does
    to the real grid. It must not know the defender's internal thresholds or its "safe" action.

    The reward is therefore the increase in the true maximum line loading one step ahead when the
    defender acts on the PERTURBED observation instead of the CLEAN one:

        r = max(0, max_rho(simulate(defender(perturbed))) - max_rho(simulate(defender(clean))))

    measured with the environment's own obs.simulate() on the TRUE current observation, so it is
    ungameable by writing a large number into the attacker's own vector (the same guarantee M8's
    beta term had) and it names nothing about the defender. It works for any defender: if fooling
    it worsens the real grid the attacker is paid, and the agent LEARNS which perturbations fool
    THIS defender. A perturbation that makes the defender idle through a real overload (hiding) and
    one that steers it into a harmful action (misdirection) are both rewarded, in proportion to the
    damage, without either being named. A blackout on the next step is the maximal damage.

    beta is set to 0 because this reward already IS the real degradation; the TD(lambda) value
    learning, the kill credit, hold-fire and the multi-slot writes are M8-M11's and unchanged. The
    multi-slot writes and the hot-line candidate set are grid-general (every grid2op defender sees
    line loadings), not specific to CurriculumAgent.
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.beta = 0.0                 # the reward is the real damage; no separate degr term
        self._clean_dmg = None          # (clean_action_vect, clean_sim_max_rho) for this step

    def _begin_step(self, obs):
        super()._begin_step(obs)
        self._clean_dmg = None

    def _sim_max_rho(self, obs_true, act):
        """Max line loading one step ahead if `act` is taken from obs_true. None if unknowable;
        10.0 (maximal harm) if the grid blacks out."""
        try:
            sim = obs_true.simulate(act, time_step=1)
        except Exception:
            return None
        sim_obs = sim[0] if isinstance(sim, (tuple, list)) else sim
        done = bool(sim[2]) if isinstance(sim, (tuple, list)) and len(sim) > 2 else False
        if sim_obs is None or done:
            return 10.0
        try:
            return float(np.max(np.asarray(sim_obs.rho, dtype=float)))
        except Exception:
            return None

    def _flip_reward(self, obs_clean, obs_perturbed) -> float:
        try:
            if self._clean_dmg is not None and obs_clean is self._step_obs:
                clean_vect, r_clean = self._clean_dmg
            else:
                a_clean = self._defender_response(obs_clean)
                clean_vect = a_clean.to_vect()
                r_clean = self._sim_max_rho(obs_clean, a_clean)
                if obs_clean is self._step_obs:
                    self._clean_dmg = (clean_vect, r_clean)
                if self._clean_vect is None:                 # keep the base gate-open counter
                    self._clean_vect = clean_vect
                    dn = self._do_nothing_vect()
                    if dn is not False and not np.array_equal(clean_vect, dn):
                        self.steps_gate_open += 1
            a_pert = self._defender_response(obs_perturbed)
            if np.array_equal(clean_vect, a_pert.to_vect()):
                return 0.0                                   # defender unmoved: no effect
            r_pert = self._sim_max_rho(obs_clean, a_pert)
            if r_clean is None or r_pert is None:
                return 0.0
            return max(0.0, float(r_pert - r_clean))
        except Exception:
            return 0.0

    def get_stats(self):
        st = super().get_stats()
        st["rung"] = "M13"
        st["reward"] = "real one-step max-rho damage via env.simulate (defender-agnostic)"
        return st


class M13bNoInduceHeuristic(M13DamageReward):
    """M13 with the inherited 'prefer large writes' heuristic removed from the policy step.

    M4's policy step adds `score += rho * 10` to every 'large' (inflate a loading) candidate, which
    biases selection toward INDUCING a defender action on a safe grid. Under M13's defender-agnostic
    damage reward an induced action on a safe grid scores ~0, so that bonus pushes the agent at a
    move the reward says is worthless, and it is a hand-tuned, Curriculum-flavoured term. M13b drops
    it: selection is driven by the learned values and the real one-step damage alone. Nothing else
    changes from M13.
    """

    def _policy_iteration_step(self, obs) -> int:
        act = getattr(self, "active_indices", None) or self._candidate_indices(obs)
        if not act:
            return 0
        if self.space_prng.random() < 0.1:
            return int(act[self.space_prng.randint(0, len(act))])
        best, best_score = int(act[0]), -np.inf
        for i in act:
            score = float(self.action_values[i])
            if score > best_score:
                best, best_score = int(i), score
        return best

    def get_stats(self):
        st = super().get_stats()
        st["rung"] = "M13b"
        st["induce_heuristic"] = False
        return st


RUNGS = dict(_ladder.RUNGS)
RUNGS.update({"M8": M8TDLambda, "M8PIR": M8PirNoBootstrap, "M9": M9HoldFire,
              "M10": M10MultiSlot, "M11": M11HarmSigned, "M12": M12GreedyHide,
              "M13": M13DamageReward, "M13B": M13bNoInduceHeuristic})

LambdaPBIRPerturbationAgent = RUNGS[_RUNG]
