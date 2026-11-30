"""Tests for reproducible sampling in dataset/get_dataset.py.

The processors are run on small synthetic stand-ins for the source files, so
these tests need neither the real datasets nor network access.
"""

import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "dataset"))

import get_dataset  # noqa: E402

KINDS = ["gsm8k", "alpaca", "lmsys"]
# Sampling only happens when more candidates than MAX_SAMPLES pass the filter.
N_CANDIDATES = 60
N_SAMPLED = 20
# Rows that must be filtered out by process_lmsys.
LMSYS_REJECTED_IDS = ["fr", "assistant", "broken", "long"]


def _conversation(i, role="user", content=None):
    return str([{"role": role, "content": content or f"prompt number {i}"}])


def _make_inputs(tmp_path):
    """Write synthetic source files and return (name, processor, config) triples."""
    # Every 7th question is longer than max_len and must be filtered out.
    gsm8k = pd.DataFrame(
        {
            "question": [
                ("long question " * 20) if i % 7 == 0 else f"question {i}"
                for i in range(N_CANDIDATES)
            ],
            "answer": [f"answer {i}" for i in range(N_CANDIDATES)],
        }
    )
    gsm8k_path = tmp_path / "gsm8k.parquet"
    gsm8k.to_parquet(gsm8k_path, index=False)

    # Every 6th instruction is longer than max_len and must be filtered out.
    alpaca = pd.DataFrame(
        {
            "instruction": [
                ("long instruction " * 20) if i % 6 == 0 else f"instruction {i}"
                for i in range(N_CANDIDATES)
            ],
            "input": [f"input {i}" for i in range(N_CANDIDATES)],
            "output": [f"output {i}" for i in range(N_CANDIDATES)],
        }
    )
    alpaca_path = tmp_path / "alpaca.parquet"
    alpaca.to_parquet(alpaca_path, index=False)

    # Valid English conversations plus rows that must be skipped: another
    # language, assistant speaking first, unparsable conversation, too long.
    valid = {
        "conversation_id": "id0",
        "model": "m",
        "conversation": _conversation(0),
        "turn": "1",
        "language": "English",
        "openai_moderation": str([{"categories": {"hate": False}}]),
        "redacted": "false",
    }
    rows = [
        {**valid, "conversation_id": f"id{i}", "conversation": _conversation(i)}
        for i in range(N_CANDIDATES)
    ]
    rows.append({**valid, "conversation_id": "fr", "language": "French"})
    rows.append(
        {
            **valid,
            "conversation_id": "assistant",
            "conversation": _conversation(0, role="assistant"),
        }
    )
    rows.append({**valid, "conversation_id": "broken", "conversation": "[{'role': "})
    rows.append(
        {
            **valid,
            "conversation_id": "long",
            "conversation": _conversation(0, content="x" * 500),
        }
    )
    lmsys_path = tmp_path / "lmsys.csv"
    with lmsys_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(valid))
        writer.writeheader()
        writer.writerows(rows)

    out_dir = tmp_path / "out"
    return [
        (
            "gsm8k",
            get_dataset.process_gsm8k,
            {
                "name": "gsm8k",
                "input_file": gsm8k_path,
                "output_file": out_dir / "gsm8k.jsonl",
                "max_len": 150,
                "processor": "process_gsm8k",
            },
        ),
        (
            "alpaca",
            get_dataset.process_alpaca,
            {
                "name": "alpaca",
                "input_file": alpaca_path,
                "output_file": out_dir / "alpaca.jsonl",
                "max_len": 100,
                "processor": "process_alpaca",
            },
        ),
        (
            "lmsys",
            get_dataset.process_lmsys,
            {
                "name": "lmsys",
                "input_file": lmsys_path,
                "output_file": out_dir / "lmsys.jsonl",
                "max_len": 100,
                "processor": "process_lmsys",
            },
        ),
    ]


def _read(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _sample(processor, config, **kwargs):
    Path(config["output_file"]).parent.mkdir(parents=True, exist_ok=True)
    processor(config, **kwargs)
    return _read(config["output_file"])


@pytest.fixture
def datasets(tmp_path, monkeypatch):
    monkeypatch.setattr(get_dataset, "MAX_SAMPLES", N_SAMPLED)
    return {name: (processor, config) for name, processor, config in _make_inputs(tmp_path)}


@pytest.fixture
def restore_global_rng():
    """Restore the global `random` / NumPy generators after a test reseeds them."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    yield
    random.setstate(python_state)
    np.random.set_state(numpy_state)


class TestSeedReproducibility:
    """Tests for seeded sampling in the dataset processors."""

    @pytest.mark.parametrize("kind", KINDS)
    def test_same_seed_gives_identical_files(self, datasets, kind):
        """Test that a fixed seed reproduces the same sample."""
        processor, config = datasets[kind]
        first = _sample(processor, config, seed=42)
        second = _sample(processor, config, seed=42)
        assert first == second

    @pytest.mark.parametrize("kind", KINDS)
    def test_different_seed_gives_different_sample(self, datasets, kind):
        """Test that the seed actually controls which rows are drawn."""
        processor, config = datasets[kind]
        assert _sample(processor, config, seed=42) != _sample(
            processor, config, seed=43
        )

    @pytest.mark.parametrize("kind", KINDS)
    def test_sample_ignores_global_rng_state(self, datasets, restore_global_rng, kind):
        """Test that the sample does not depend on global `random` / NumPy state.

        `DataFrame.sample` draws from NumPy's global generator unless a
        `random_state` is given, so seeding only `random` is not enough.
        """
        processor, config = datasets[kind]
        random.seed(0)
        np.random.seed(0)
        first = _sample(processor, config, seed=42)

        random.seed(987654321)
        np.random.seed(987654321)
        second = _sample(processor, config, seed=42)
        assert first == second

    @pytest.mark.parametrize("kind", KINDS)
    def test_default_seed_is_reproducible(self, datasets, kind):
        """Test that calling a processor without a seed is reproducible too."""
        processor, config = datasets[kind]
        assert _sample(processor, config) == _sample(processor, config)

    def test_fixture_exercises_filtering_and_sampling(self, datasets):
        """Test that the synthetic inputs hit the sampling path and filters."""
        gsm8k = _sample(*datasets["gsm8k"], seed=42)
        assert len(gsm8k) == N_SAMPLED
        assert all("long question" not in row["question"] for row in gsm8k)

        alpaca = _sample(*datasets["alpaca"], seed=42)
        assert len(alpaca) == N_SAMPLED
        assert all("long instruction" not in row["instruction"] for row in alpaca)

        lmsys = _sample(*datasets["lmsys"], seed=42)
        assert len(lmsys) == N_SAMPLED
        ids = {row["conversation_id"] for row in lmsys}
        assert not ids & set(LMSYS_REJECTED_IDS)


class TestSeedWiring:
    """Tests that the seed reaches every processor from the command line."""

    def test_main_passes_seed_to_every_dataset(self, tmp_path, monkeypatch):
        """Test that main() forwards its seed to all three processors."""
        monkeypatch.setattr(get_dataset, "MAX_SAMPLES", N_SAMPLED)
        triples = _make_inputs(tmp_path)
        monkeypatch.setattr(get_dataset, "DATASETS_CONFIG", [c for _, _, c in triples])
        monkeypatch.setattr(get_dataset, "OUTPUT_DIR", tmp_path / "out")

        get_dataset.main(seed=7)

        for name, processor, config in triples:
            expected = _sample(
                processor,
                {**config, "output_file": tmp_path / f"expected_{name}.jsonl"},
                seed=7,
            )
            assert _read(config["output_file"]) == expected, name

    def test_cli_seed_defaults_to_42(self, monkeypatch):
        """Test the documented default."""
        monkeypatch.setattr(sys, "argv", ["get_dataset.py"])
        assert get_dataset.parse_args().seed == 42

    def test_cli_accepts_seed_flag(self, monkeypatch):
        """Test that --seed is parsed."""
        monkeypatch.setattr(sys, "argv", ["get_dataset.py", "--seed", "7"])
        assert get_dataset.parse_args().seed == 7

    @pytest.mark.parametrize("seed", ["-1", str(2**32)])
    def test_cli_rejects_seed_numpy_cannot_use(self, monkeypatch, seed):
        """Test that a seed outside NumPy's range is rejected up front.

        random.Random() would accept such a seed, so without the check the
        parquet datasets would fail while the CSV dataset would still work.
        """
        monkeypatch.setattr(sys, "argv", ["get_dataset.py", "--seed", seed])
        with pytest.raises(SystemExit):
            get_dataset.parse_args()
