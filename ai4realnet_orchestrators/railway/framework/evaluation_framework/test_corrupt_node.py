"""
corrupt_node() on Flatland's own TreeObs nodes.

In flatland-rl 4.x a TreeObs Node's speed_min_fractional is a fractions.Fraction once
the train has departed (an int 0 before). np.isfinite() rejects a Fraction, so a
"speed" corruption with severity != 1.0 raised a TypeError and failed every .pkl
submission's evaluation. These tests use real TreeObs nodes, in the
environment the runner builds, so a field type changing upstream shows up here.
"""

import os
import sys
from fractions import Fraction

import numpy as np
import pytest

FRAMEWORK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if FRAMEWORK_DIR not in sys.path:
    sys.path.insert(0, FRAMEWORK_DIR)

from flatland.envs.line_generators import sparse_line_generator  # noqa: E402
from flatland.envs.observations import Node, TreeObsForRailEnv  # noqa: E402
from flatland.envs.rail_env import RailEnv  # noqa: E402
from flatland.envs.rail_env_action import RailEnvActions  # noqa: E402
from flatland.envs.rail_generators import sparse_rail_generator  # noqa: E402

from perturbation_agents.utils import (  # noqa: E402
    CORRUPTION_TYPES,
    NODE_FIELDS,
    corrupt_node,
    corrupt_obs_dict,
)

# Field each severity-scaled corruption writes, and the plausible value it targets.
TARGETS = {
    "conflict": ("dist_potential_conflict", 0.0),
    "target": ("dist_min_to_target", 1e6),
    "speed": ("speed_min_fractional", 0.0),
    "direction": ("num_agents_opposite_direction", 100.0),
    "malfunction": ("num_agents_malfunctioning", 100.0),
}


def _node(**overrides):
    fields = {f: 0 for f in NODE_FIELDS}
    fields["childs"] = {}
    fields.update(overrides)
    return Node(**fields)


@pytest.fixture(scope="module")
def departed_obs():
    """TreeObs after the trains have departed, in the runner's environment."""
    env = RailEnv(
        width=37, height=37,
        rail_generator=sparse_rail_generator(max_num_cities=2, seed=0),
        line_generator=sparse_line_generator(),
        number_of_agents=3,
        obs_builder_object=TreeObsForRailEnv(max_depth=2),
    )
    obs, _ = env.reset(random_seed=0)
    for _ in range(5):
        obs, *_ = env.step({h: RailEnvActions.MOVE_FORWARD for h in obs})
    return obs


def test_the_fixture_reaches_a_fraction_speed(departed_obs):
    """Guard: without a Fraction in the obs, the tests below prove nothing."""
    assert any(isinstance(n.speed_min_fractional, Fraction) for n in departed_obs.values())


@pytest.mark.parametrize("corruption_type", sorted(TARGETS))
@pytest.mark.parametrize("severity", [0.5, 10.0])
def test_scaled_corruption_of_a_real_tree_obs(departed_obs, corruption_type, severity):
    field, plausible = TARGETS[corruption_type]
    for handle, node in departed_obs.items():
        out = corrupt_obs_dict(departed_obs, handle, corruption_type, severity)[handle]
        clean = float(getattr(node, field))
        assert getattr(out, field) == pytest.approx(clean + severity * (plausible - clean))
        # In this fixture dist_potential_conflict is already 0, the value "conflict" writes,
        # so that case is checked on a made-up node in the tests below.
        if clean != plausible:
            assert getattr(out, field) != pytest.approx(clean)


def test_fraction_speed_is_scaled_from_its_value():
    out = corrupt_node(_node(speed_min_fractional=Fraction(1, 2)), "speed", severity=10.0)
    # written = clean + severity * (plausible - clean) = 0.5 + 10 * (0 - 0.5)
    assert out.speed_min_fractional == pytest.approx(-4.5)


@pytest.mark.parametrize("clean", [None, -np.inf, np.inf, np.nan])
def test_missing_or_non_finite_clean_value_counts_as_zero(clean):
    out = corrupt_node(_node(dist_potential_conflict=clean), "conflict", severity=2.0)
    # clean treated as 0.0: 0 + 2 * (0 - 0)
    assert out.dist_potential_conflict == 0.0
    out = corrupt_node(_node(num_agents_malfunctioning=clean), "malfunction", severity=2.0)
    assert out.num_agents_malfunctioning == pytest.approx(200.0)


def test_other_corruptions_leave_a_fraction_speed_unchanged():
    node = _node(speed_min_fractional=Fraction(1, 3))
    for corruption_type in set(CORRUPTION_TYPES) - {"speed", "blank"}:
        assert corrupt_node(node, corruption_type, severity=3.0).speed_min_fractional == Fraction(1, 3)
