import os
from pathlib import Path
from threading import Lock

from .domain import MODEL_NAME, MODEL_REPOSITORY, MODEL_REVISION

MODEL_FILES = [
    "model_optimized.onnx",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]


class LocalEmbeddings:
    def __init__(self) -> None:
        from fastembed import TextEmbedding
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        cache = os.environ.get("CAMPUS_MODEL_CACHE", ".model-cache")
        options = dict(
            repo_id=MODEL_REPOSITORY,
            revision=MODEL_REVISION,
            cache_dir=cache,
            allow_patterns=MODEL_FILES,
        )
        try:
            path = snapshot_download(**options, local_files_only=True)
        except LocalEntryNotFoundError:
            path = snapshot_download(**options)
        else:
            if not all(Path(path, file).is_file() for file in MODEL_FILES):
                path = snapshot_download(**options)
        self._model = TextEmbedding(
            model_name=MODEL_NAME,
            specific_model_path=path,
            cache_dir=cache,
            threads=2,
        )
        self._lock = Lock()

    def embed(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            return [vector.tolist() for vector in self._model.embed(texts, batch_size=16)]
