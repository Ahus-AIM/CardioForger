"""Left- and right-heart connected boundaries sampled together as one immersed marker set.

The two connected fluid surfaces (LA--MV--LV--aortic root and RA--TV--RV) are disjoint closed
surfaces separated by the septum, so one solver can carry both: their markers are concatenated and
the periodic projection keeps each side divergence-free. Right-heart port ids are offset by
``RIGHT_GROUP_OFFSET`` so measured port fluxes never collide with the left ids. Everything else
(motion, closure, profiles, audit) stays inside each ``ConnectedDeviceBoundary``.
"""

import torch

from cardioforger.flow.vortical_flow import MarkerBoundary

RIGHT_GROUP_OFFSET = 10


def concatenate_markers(left, right):
    """One MarkerBoundary from two; the right heart's port ids are shifted past the left's."""
    fields = {}
    for name in (
        "position_m",
        "target_velocity_m_s",
        "normal",
        "area_m2",
        "wall_velocity_m_s",
        "port_id",
        "normal_only",
        "constraint_weights",
    ):
        first, second = getattr(left, name), getattr(right, name)
        if (first is None) != (second is None):
            raise ValueError(f"Both hearts must define or omit marker field {name}")
        if first is None:
            fields[name] = None
        elif name == "port_id":
            fields[name] = torch.cat((first, second + RIGHT_GROUP_OFFSET))
        else:
            fields[name] = torch.cat((first, second))
    return MarkerBoundary(**fields)


class CombinedHeartBoundary:
    """Sample/audit one or two connected boundaries through the left-heart interface."""

    def __init__(self, left, right=None):
        if right is not None and (
            len(left.times) != len(right.times) or abs(left.times - right.times).max() > 1e-12
        ):
            raise ValueError("Left and right replays must share the accepted source frame times")
        self.left, self.right = left, right
        self.times = left.times
        self.metadata = dict(left.metadata)
        if right is not None:
            self.metadata["model"] = "experimental-valve-free-two-sided-connected-replay-v1"
            self.metadata["right_heart_venous_return_split"] = right.metadata["venous_return_split"]

    @property
    def profile_ranges(self):
        return getattr(self.left, "profile_ranges", False)

    @profile_ranges.setter
    def profile_ranges(self, value):
        self.left.profile_ranges = value
        if self.right is not None:
            self.right.profile_ranges = value

    def sample(self, stamp):
        left = self.left.sample(stamp)
        return left if self.right is None else concatenate_markers(left, self.right.sample(stamp))

    def source_pose(self, stamp):
        """Left-heart pose (the existing interface); see ``right_source_pose``."""
        return self.left.source_pose(stamp)

    def right_source_pose(self, stamp):
        return self.right.source_pose(stamp)

    def dense_audit(self, solver, stamp, *, order=4):
        """Left-heart audit keys unchanged at top level; the right heart's nested under one key."""
        audit = self.left.dense_audit(solver, stamp, order=order)
        if self.right is not None:
            audit["right_heart"] = self.right.dense_audit(solver, stamp, order=order)
        return audit
