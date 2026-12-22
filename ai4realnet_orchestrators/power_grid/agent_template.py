"""
Power Grid Agent Template
=========================

Interface through which the power grid KPIs use an agent:

    - act(observation, reward, done): required, used by every KPI (grid2op's BaseAgent contract)
    - load(path): required, restores the trained agent
    - train(env, steps): optional, used only by the KPIs that fine-tune the agent
      (Reliability: KPI-DF-052, KPI-DF-057, KPI-DF-090); an agent without it is
      evaluated without fine-tuning

Evaluation is not part of the template: it is defined by each KPI (scenarios, reward or
metric, episodes) and is the same for every agent evaluated by that KPI.

"""
from abc import abstractmethod

from grid2op.Action import BaseAction
from grid2op.Agent import BaseAgent
from grid2op.Environment import BaseEnv
from grid2op.Observation import BaseObservation


class AI4RealNetAgent(BaseAgent):
    """Base class of the power grid agents."""

    def __init__(self, action_space, name: str):
        super().__init__(action_space)
        self.name = name

    @abstractmethod
    def act(self, observation: BaseObservation, reward: float, done: bool = False) -> BaseAction:
        """Action of the agent for ``observation``."""

    @abstractmethod
    def load(self, path: str) -> None:
        """Restore the trained agent from ``path``."""

    def train(self, env: BaseEnv, steps: int) -> None:
        """Fine-tune the agent for ``steps`` environment steps on ``env`` (optional).

        ``env`` is the Grid2Op environment of the KPI: leave it unchanged, and work on
        ``env.copy()`` to change its reward, wrap it in a gym environment, etc. It may be
        after a game over: call ``env.reset()`` before ``env.copy()``.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot be fine-tuned")

    @property
    def trainable(self) -> bool:
        """Whether the agent implements ``train``."""
        return type(self).train is not AI4RealNetAgent.train
