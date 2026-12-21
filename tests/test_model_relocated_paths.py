"""A manifest path recorded in a removed checkout resolves in this one (checksums still apply)."""

from pathlib import Path

from cardioforger.anatomy import model


def test_repository_relative_paths_of_a_removed_checkout_resolve_here(tmp_path):
    recipe = model.REPOSITORY / "pyproject.toml"
    gone = tmp_path / "gone-worktree" / "bootstrap" / "x"
    assert model.relocated(gone) == gone  # no such file here either: unchanged
    config = next((model.REPOSITORY / "src/cardioforger/imaging/configs").glob("*.json"))
    relative = config.relative_to(model.REPOSITORY)
    recorded = tmp_path / "gone-worktree" / relative
    assert model.relocated(recorded) == config
    assert model.relocated(config) == config
    assert model.relocated(Path("/nonexistent/other/file.json")) == Path(
        "/nonexistent/other/file.json"
    )
    assert recipe.exists()
