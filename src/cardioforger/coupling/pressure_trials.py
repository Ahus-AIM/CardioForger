"""Numerical initial guesses local to one pressure-coupling solve."""


class PressureTrialGuess:
    """Optional previous-trial iterate; never an accepted history or predictor.

    Construct a fresh instance for every physical step or retry. Only the
    Newton initial coordinate guess is reused; every pressure trial still
    evaluates activation and mechanics from the same accepted state.
    """

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.position = None
        self.used = 0

    def arguments(self):
        if self.position is None:
            return {}
        self.used += 1
        return {"initial_position": self.position}

    def record(self, mechanical):
        if self.enabled:
            self.position = mechanical.position.detach().clone()
