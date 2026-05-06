import pytest


def test_tokenizer_round_trip():
    pytest.importorskip("tiktoken")
    from src.tokenizer.tokenizer import TiktokenTokenizer

    tokenizer = TiktokenTokenizer("cl100k_base")
    text = "Section 3(d) preserves legal clause numbering."
    decoded = tokenizer.decode(tokenizer.encode(text))
    assert "Section" in decoded
    assert "3" in decoded
