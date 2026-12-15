import pytest


@pytest.fixture(autouse=True, scope="session")
def isolated_library_cache(tmp_path_factory):
    """Keep compiled libraries out of the user's cache during tests."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("XDG_CACHE_HOME", str(tmp_path_factory.mktemp("cache")))
        yield
