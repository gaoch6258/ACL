"""Environment registry. Importing this package registers every built-in environment."""
from rsi.envs.base import REGISTRY, Env, make_env  # noqa: F401
from rsi.envs import crux, erdos, knights, omega  # noqa: F401
