"""Transparent huge page setting of the simulation process."""


def disable_transparent_huge_pages():
    """Stop this process stalling in kernel memory compaction on large array allocations.

    Measured on the viewer host: a 100 MB allocation takes 0.02 s without huge pages but up to
    85 s with them while memory is fragmented, which made first-open server work take 30 s.
    Applies to the calling process and its children; system settings are untouched.
    """
    try:
        import ctypes

        return ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0) == 0  # PR_SET_THP_DISABLE
    except (OSError, AttributeError):
        return False
