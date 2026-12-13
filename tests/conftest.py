import pytest


@pytest.fixture
def tmp_path_with_data(tmp_path):
    """Provide a temporary directory pre-populated with a sample file."""
    sample = tmp_path / "sample.txt"
    sample.write_text("test content", encoding="utf-8")
    return tmp_path
