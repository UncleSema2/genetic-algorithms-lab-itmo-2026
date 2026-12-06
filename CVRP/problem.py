"""CVRP instances and exact permutation fitness functions."""

import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from importlib import resources
from math import isfinite, sqrt
from numbers import Integral, Real
from pathlib import Path


def _number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{label} must be a finite number") from error
    if not isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def _permutation(permutation: Sequence[int], n: int) -> tuple[int, ...]:
    try:
        if len(permutation) != n:
            raise ValueError(f"A solution must contain exactly {n} customer indices")
        values = tuple(permutation)
    except TypeError as error:
        raise ValueError(
            "A solution must be a permutation of the customer indices"
        ) from error
    if len(values) != n:
        raise ValueError(f"A solution must contain exactly {n} customer indices")
    seen = bytearray(n)
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError("Customer indices must be integers, excluding booleans")
        if value < 0 or value >= n or seen[value]:
            raise ValueError(f"A solution must be a permutation of 0, ..., {n - 1}")
        seen[value] = 1
    return values


@dataclass(frozen=True)
class ProblemInstance:
    """Customers are indexed from zero; the depot is stored separately."""

    name: str
    capacity: float
    node_q: tuple[float, ...]
    dist: tuple[tuple[float, ...], ...]
    depot_dist: tuple[float, ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Instance name must be a nonempty string")
        capacity = _number(self.capacity, "Capacity")
        if capacity <= 0:
            raise ValueError("Capacity must be positive")
        try:
            quantities = tuple(_number(q, "Demand") for q in self.node_q)
            depot = tuple(_number(d, "Distance") for d in self.depot_dist)
            distances = tuple(
                tuple(_number(d, "Distance") for d in row) for row in self.dist
            )
        except TypeError as error:
            raise ValueError("Demands and distances must be sequences") from error
        n = len(quantities)
        if n == 0:
            raise ValueError("An instance must contain at least one customer")
        if (
            len(depot) != n
            or len(distances) != n
            or any(len(row) != n for row in distances)
        ):
            raise ValueError("Distance dimensions must match the number of customers")
        if any(q < 0 or q > capacity for q in quantities):
            raise ValueError("Each demand must be between zero and vehicle capacity")
        if any(d < 0 for d in depot) or any(d < 0 for row in distances for d in row):
            raise ValueError("Distances must be nonnegative")
        object.__setattr__(self, "capacity", capacity)
        object.__setattr__(self, "node_q", quantities)
        object.__setattr__(self, "dist", distances)
        object.__setattr__(self, "depot_dist", depot)

    @property
    def n(self) -> int:
        """Number of customers, excluding the depot."""
        return len(self.node_q)

    @classmethod
    def from_xml(cls, source) -> "ProblemInstance":
        """Read an XML instance with Euclidean distances rounded to integers."""
        try:
            if isinstance(source, ET.ElementTree):
                root = source.getroot()
            elif isinstance(source, ET.Element):
                root = source
            else:
                root = ET.parse(source).getroot()

            def required(element, path):
                result = element.findtext(path)
                if result is None or not result.strip():
                    raise ValueError(f"Missing XML field: {path}")
                return result.strip()

            name = required(root, "info/name")
            if root.find("network/euclidean") is None:
                raise ValueError("Only Euclidean XML instances are supported")
            decimals = root.findtext("network/decimals", "0")
            if int(decimals) != 0:
                raise ValueError(
                    "Only integer-rounded Euclidean distances are supported"
                )
            nodes = {}
            for node in root.findall("network/nodes/node"):
                node_id = int(node.attrib["id"])
                if node_id in nodes:
                    raise ValueError("Duplicate XML node identifier")
                x, y = float(required(node, "cx")), float(required(node, "cy"))
                if not isfinite(x) or not isfinite(y):
                    raise ValueError("Node coordinates must be finite")
                nodes[node_id] = (x, y)
            profiles = root.findall("fleet/vehicle_profile")
            if len(profiles) != 1:
                raise ValueError("Exactly one vehicle profile is required")
            profile = profiles[0]
            depot_id = int(required(profile, "departure_node"))
            if (
                depot_id != int(required(profile, "arrival_node"))
                or depot_id not in nodes
            ):
                raise ValueError(
                    "Departure and arrival must identify the same existing depot"
                )
            capacity = float(required(profile, "capacity"))
            customer_ids = sorted(node_id for node_id in nodes if node_id != depot_id)
            demands = {}
            for request in root.findall("requests/request"):
                node_id = int(request.attrib["node"])
                if node_id == depot_id or node_id not in nodes or node_id in demands:
                    raise ValueError("Each request must identify a distinct customer")
                demands[node_id] = float(required(request, "quantity"))
            if set(demands) != set(customer_ids):
                raise ValueError("Exactly one request is required for every customer")

            def distance(a, b):
                x1, y1 = nodes[a]
                x2, y2 = nodes[b]
                return int(round(sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)))

            depot = tuple(distance(depot_id, node_id) for node_id in customer_ids)
            n = len(customer_ids)
            distances = [[0] * n for _ in range(n)]
            for i, a in enumerate(customer_ids):
                for j in range(i):
                    distances[i][j] = distances[j][i] = distance(a, customer_ids[j])
            return cls(
                name,
                capacity,
                tuple(demands[i] for i in customer_ids),
                distances,
                depot,
            )
        except (ET.ParseError, KeyError, TypeError, OverflowError) as error:
            raise ValueError(f"Invalid CVRP XML instance: {error}") from error

    def _optimal_split(self, p: tuple[int, ...]) -> tuple[float, list[int]]:
        dp = [0.0] + [float("inf")] * self.n
        previous = [0] * (self.n + 1)
        for end in range(self.n):
            load = 0.0
            chain = 0.0
            for start in range(end, -1, -1):
                load += self.node_q[p[start]]
                if load > self.capacity:
                    break
                route_cost = self.depot_dist[p[start]] + chain + self.depot_dist[p[end]]
                candidate = dp[start] + route_cost
                if candidate < dp[end + 1]:
                    dp[end + 1] = candidate
                    previous[end + 1] = start
                if start > 0:
                    chain += self.dist[p[start - 1]][p[start]]
        return dp[-1], previous

    def dynamic_programming_fitness(self, permutation: Sequence[int]) -> float:
        """Minimum route length over all capacity-feasible contiguous splits."""
        p = _permutation(permutation, self.n)
        cost, _ = self._optimal_split(p)
        return cost

    @cached_property
    def _native(self):
        try:
            from ._cvrp_cpp import CVRP
        except ImportError as error:
            raise ImportError(
                "The C++ fitness extension is unavailable. Build the project or select backend='python'."
            ) from error
        return CVRP(self.depot_dist, self.dist, self.node_q, self.capacity)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_native", None)
        return state

    def routes(
        self, permutation: Sequence[int], *, backend="python"
    ) -> list[list[int]]:
        """Decode an optimal capacity-feasible contiguous DP split."""
        if backend == "cpp":
            return self._native.routes(permutation)
        if backend != "python":
            raise ValueError("backend must be 'cpp' or 'python'")
        p = _permutation(permutation, self.n)
        cost, previous = self._optimal_split(p)
        if not isfinite(cost):
            raise ValueError("Route cost must be finite")
        routes = []
        end = self.n
        while end:
            start = previous[end]
            routes.append([int(customer) for customer in p[start:end]])
            end = start
        routes.reverse()
        return routes


def available_instances() -> tuple[str, ...]:
    """Names of the XML instances included in the installed package."""
    dataset = resources.files("CVRP").joinpath("dataset")
    return tuple(
        sorted(
            item.name[:-4]
            for item in dataset.iterdir()
            if item.is_file() and item.name.endswith(".xml")
        )
    )


def load_instance(name_or_path) -> ProblemInstance:
    """Load a bundled instance by name, or an XML instance from a file path."""
    path = Path(name_or_path)
    if path.is_file():
        return ProblemInstance.from_xml(path)
    name = str(name_or_path)
    if "/" in name or "\\" in name:
        raise FileNotFoundError(path)
    return load_bundled_instance(name)


def load_bundled_instance(name: str) -> ProblemInstance:
    """Load an instance exclusively from the installed benchmark dataset."""
    if Path(name).name != name or name in (".", ".."):
        raise FileNotFoundError(f"Unknown CVRP instance: {name}")
    filename = name if name.endswith(".xml") else name + ".xml"
    source = resources.files("CVRP").joinpath("dataset").joinpath(filename)
    if not source.is_file():
        raise FileNotFoundError(f"Unknown CVRP instance: {name}")
    with source.open("rb") as stream:
        return ProblemInstance.from_xml(stream)


def make_fitness(
    instance: ProblemInstance, backend: str = "cpp"
) -> Callable[[Sequence[int]], float]:
    """Create the DP split fitness callable for a fixed instance."""
    if backend == "python":
        return instance.dynamic_programming_fitness
    if backend != "cpp":
        raise ValueError("backend must be 'cpp' or 'python'")
    return instance._native.dynamic_programming_fitness
