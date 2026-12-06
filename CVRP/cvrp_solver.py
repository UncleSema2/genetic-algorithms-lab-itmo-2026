"""Default laboratory solver: the distance-guided gray-box EA."""

from .algorithms import GrayBoxEA


class CVRPSolver(GrayBoxEA):
    """A budgeted CVRP solver using distance-guided mutations."""
