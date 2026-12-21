"""Named Newmark policies; damped mode is an experimental numerical method."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NewmarkOptions:
    mode: str = "upstream"

    def __post_init__(self):
        if self.mode not in ("upstream", "damped"):
            raise ValueError("Newmark mode must be 'upstream' or 'damped'")

    @property
    def beta(self):
        return 0.3 if self.mode == "upstream" else 0.3025

    @property
    def gamma(self):
        return 0.6

    def metadata(self):
        return {
            "policy": "newmark-v1",
            "mode": self.mode,
            "beta": self.beta,
            "gamma": self.gamma,
        }

    @classmethod
    def from_metadata(cls, value):
        """Only an absent older field means upstream; malformed fields fail closed."""
        if value is None:
            return cls()
        if not isinstance(value, dict) or set(value) != {"policy", "mode", "beta", "gamma"}:
            raise ValueError("Malformed Newmark integration metadata")
        options = cls(value["mode"])
        if (
            value["policy"] != "newmark-v1"
            or type(value["beta"]) is not float
            or type(value["gamma"]) is not float
            or value != options.metadata()
        ):
            raise ValueError("Unknown or inconsistent Newmark integration metadata")
        return options
