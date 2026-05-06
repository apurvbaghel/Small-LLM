from __future__ import annotations


class TiktokenTokenizer:
    def __init__(self, encoding_name: str = "cl100k_base"):
        import tiktoken

        self.encoding_name = encoding_name
        self._encoding = tiktoken.get_encoding(encoding_name)

    def encode(self, text: str) -> list[int]:
        return self._encoding.encode(text)

    def decode(self, token_ids: list[int]) -> str:
        return self._encoding.decode([int(t) for t in token_ids])

    @property
    def vocab_size(self) -> int:
        return self._encoding.n_vocab
