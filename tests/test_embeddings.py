import numpy as np
import pytest

from askrepo.embeddings.local import LocalEmbedder

class FakeModel:
    max_seq_length = 10

    def get_sentence_embedding_dimension(self):
        return 3

    def tokenizer(self, texts, **kwargs):
        return {
            "input_ids": [
                [0] * (len(text.split()) + 2)
                for text in texts
            ]
        }

    def encode(self, texts, **kwargs):
        return np.tile(
            [1.0, 0.0, 0.0],
            (len(texts), 1),
        )

@pytest.fixture
def embedder():
    return LocalEmbedder(model=FakeModel())

def test_embedding_shape(embedder):
    result = embedder.embed(
        ["first chunk", "second chunk"]
    )

    assert result.shape == (2, 3)

def test_embedding_dtype(embedder):
    result = embedder.embed(["example"])

    assert result.dtype == np.float32

def test_embedding_normalization(embedder):
    result = embedder.embed(
        ["first", "second"]
    )

    norms = np.linalg.norm(result, axis=1)

    assert np.allclose(norms, 1.0)

def test_token_lengths(embedder):
    result = embedder.token_lengths(
        ["hello world", "python"]
    )

    assert result == [4, 3]

def test_reject_oversized_input(embedder):
    text = "word " * 20

    with pytest.raises(ValueError, match="tokens"):
        embedder.embed([text])

def test_reject_empty_inputs(embedder):
    with pytest.raises(ValueError):
        embedder.embed([])

def test_reject_blank_input(embedder):
    with pytest.raises(ValueError):
        embedder.embed(["   "])

def test_reject_invalid_batch_size(embedder):
    with pytest.raises(ValueError):
        embedder.embed(["example"], batch_size=0)

def test_reject_non_finite_embeddings(embedder, monkeypatch):
    monkeypatch.setattr(
        embedder.model,
        "encode",
        lambda *args, **kwargs: np.array(
            [[np.nan, 0.0, 0.0]]
        ),
    )

    with pytest.raises(ValueError, match="invalid numerical"):
        embedder.embed(["example"])