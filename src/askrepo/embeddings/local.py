import numpy as np

DEFAULT_MODEL = "Alibaba-NLP/gte-modernbert-base"

class LocalEmbedder:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "cpu",
        model=None,
        *,
        revision: str | None = None,
        local_files_only: bool = True,
    ):
        self.model_name = model_name
        self.device = device
        self.revision = revision

        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                model_name,
                device=device,
                revision=revision,
                local_files_only=local_files_only,
                trust_remote_code=False,
                model_kwargs={"use_safetensors": True},
            )

        self.model = model

        get_dimension = getattr(
            self.model,
            "get_embedding_dimension",
            None,
        )

        if get_dimension is None:
            get_dimension = (
                self.model.get_sentence_embedding_dimension
            )

        self.dimension = int(get_dimension())

        self.max_input_tokens = int(
            self.model.max_seq_length
        )

    def token_lengths(self, texts: list[str]) -> list[int]:
        if not texts:
            return []

        encoded = self.model.tokenizer(
            texts,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_attention_mask=False,
        )

        return [
            len(token_ids)
            for token_ids in encoded["input_ids"]
        ]

    def embed(
        self,
        texts: list[str],
        batch_size: int = 8,
        show_progress: bool = False,
    ) -> np.ndarray:

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        if not texts:
            raise ValueError("At least one input is required.")

        if any(not text.strip() for text in texts):
            raise ValueError("Embedding inputs cannot be blank.")

        lengths = self.token_lengths(texts)

        for index, length in enumerate(lengths):
            if length > self.max_input_tokens:
                raise ValueError(
                    f"Input {index} contains {length} tokens; "
                    f"model supports {self.max_input_tokens}."
                )

        embeddings = self.model.encode(
            texts,
            prompt="",
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        expected_shape = (
            len(texts),
            self.dimension,
        )

        if embeddings.shape != expected_shape:
            raise ValueError(
                f"Unexpected embedding shape: "
                f"{embeddings.shape}"
            )

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Embeddings contain invalid numerical values."
            )

        norms = np.linalg.norm(embeddings, axis=1)

        if not np.allclose(norms, 1.0, atol=1e-5):
            raise ValueError(
                "Embeddings are not unit normalized."
            )

        return embeddings