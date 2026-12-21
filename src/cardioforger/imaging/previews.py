"""Optional static figure dependency; image formation never depends on Matplotlib."""


def figure_writer(metadata=None):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        if metadata is not None:
            metadata["previews"] = "skipped: matplotlib (optional 'reports' extra) is not installed"
        return None
    return plt
