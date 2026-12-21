"""Optional interval-local input staging; no physical state or clocks are cached."""

import torch


def population_signature(populations):
    return tuple((id(p), id(i), i.data_ptr(), i._version, p.count) for i, p in populations)


class IntervalInputs:
    def __init__(self, ep):
        self.reaction = torch.empty_like(ep.voltage)
        self.zeros = [torch.zeros_like(p.voltage) for _, p in ep.populations]
        self.stretches = [None] * len(ep.populations)
        self.stretch_key = None

    def reaction_buffer(self, voltage):
        # Conduction must retain the original pre-step voltage, including when a
        # diffusion implementation returns a view of its reaction argument.
        if self.reaction.untyped_storage().data_ptr() == voltage.untyped_storage().data_ptr():
            self.reaction = torch.empty_like(voltage)
        return self.reaction

    def stretch(self, ep, number, index):
        key = (id(ep.stretch), ep.stretch.data_ptr(), ep.stretch._version)
        if key != self.stretch_key:
            self.stretches = [None] * len(self.stretches)
            self.stretch_key = key
        if self.stretches[number] is None:
            self.stretches[number] = ep.stretch[index]
        return self.stretches[number]
