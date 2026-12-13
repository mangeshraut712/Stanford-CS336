import pytest

from cs336_basics.tokenizer import Tokenizer


@pytest.mark.parametrize(
    ("special_tokens", "chunks"),
    [
        (["<x>", "<x>tail"], ["before <x>", "tail after"]),
        (["<x>", "a<x>tail"], ["before a<x>", "tail after"]),
    ],
)
def test_streaming_waits_for_an_earlier_or_longer_special_token(special_tokens, chunks):
    vocab = {index: bytes([index]) for index in range(256)}
    vocab.update({256 + index: token.encode("utf-8") for index, token in enumerate(special_tokens)})
    tokenizer = Tokenizer(vocab, merges=[], special_tokens=special_tokens)

    expected = tokenizer.encode("".join(chunks))
    assert 257 in expected and 256 not in expected
    assert list(tokenizer.encode_iterable(chunks)) == expected


def test_streaming_emits_the_shorter_match_if_the_prefix_never_completes():
    vocab = {index: bytes([index]) for index in range(256)}
    vocab.update({256: b"<x>", 257: b"<x>tail"})
    tokenizer = Tokenizer(vocab, merges=[], special_tokens=["<x>", "<x>tail"])

    for chunks in (["<x>"], ["<x>", " matters"]):
        expected = tokenizer.encode("".join(chunks))
        assert 256 in expected and 257 not in expected
        assert list(tokenizer.encode_iterable(chunks)) == expected


@pytest.mark.parametrize("suffix", [" no", "tail"])
def test_deferred_special_preserves_whitespace_merge(suffix):
    vocab = {index: bytes([index]) for index in range(256)}
    vocab.update({256: b"<x>", 257: b" <x>tail", 258: b"\n "})
    tokenizer = Tokenizer(vocab, merges=[(b"\n", b" ")], special_tokens=["<x>", " <x>tail"])
    text = "before\n <x>" + suffix
    expected = tokenizer.encode(text)
    assert (258 in expected) == (suffix == " no")
    for split in range(1, len(text)):
        assert list(tokenizer.encode_iterable([text[:split], text[split:]])) == expected
