import pytest

from post_training_cookbook.datasets import registry

from ._fakes import load_toy_dataset


@pytest.fixture(autouse=True)
def _patch_toy_datasets(monkeypatch):
    original = registry.load_dataset

    def _load(hf_name, *args, **kwargs):
        if hf_name.startswith("toy/"):
            return load_toy_dataset(hf_name)
        return original(hf_name, *args, **kwargs)

    monkeypatch.setattr(registry, "load_dataset", _load)
