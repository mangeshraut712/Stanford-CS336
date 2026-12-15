from __future__ import annotations

import json
import os
import regex
from collections import Counter
from collections.abc import Generator, Iterable
from multiprocessing import Pool

from cs336_basics.pretokenization_example import find_chunk_boundaries

GPT2_PAT = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def _token_length(token: str) -> int:
    return len(token)


def _split_on_special_tokens(text: str, special_tokens: list[str]) -> list[str]:
    if not special_tokens:
        return [text]
    ordered = sorted(special_tokens, key=_token_length, reverse=True)
    pattern = "|".join(regex.escape(token) for token in ordered)
    return regex.split(f"({pattern})", text)


def _pretokenize_bytes(text: str) -> list[bytes]:
    return [match.encode("utf-8") for match in regex.findall(GPT2_PAT, text)]


def _merge_pair_in_word(word: tuple[bytes, ...], pair: tuple[bytes, bytes]) -> tuple[bytes, ...]:
    merged: list[bytes] = []
    i = 0
    while i < len(word):
        if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
            merged.append(word[i] + word[i + 1])
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return tuple(merged)


def _add_word_pair_counts(
    pair_counts: Counter[tuple[bytes, bytes]],
    word: tuple[bytes, ...],
    count: int,
) -> None:
    for index in range(len(word) - 1):
        pair_counts[(word[index], word[index + 1])] += count


def _remove_word_pair_counts(
    pair_counts: Counter[tuple[bytes, bytes]],
    word: tuple[bytes, ...],
    count: int,
) -> None:
    for index in range(len(word) - 1):
        pair = (word[index], word[index + 1])
        pair_counts[pair] -= count
        if pair_counts[pair] <= 0:
            del pair_counts[pair]


def _word_has_pair(word: tuple[bytes, ...], pair: tuple[bytes, bytes]) -> bool:
    return any((word[index], word[index + 1]) == pair for index in range(len(word) - 1))


def _pairs_in_word(word: tuple[bytes, ...]) -> list[tuple[bytes, bytes]]:
    return [(word[index], word[index + 1]) for index in range(len(word) - 1)]


def _register_word(
    pair_to_words: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]],
    word: tuple[bytes, ...],
) -> None:
    for pair in _pairs_in_word(word):
        pair_to_words.setdefault(pair, set()).add(word)


def _unregister_word(
    pair_to_words: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]],
    word: tuple[bytes, ...],
) -> None:
    for pair in _pairs_in_word(word):
        words = pair_to_words.get(pair)
        if words is None:
            continue
        words.discard(word)
        if not words:
            del pair_to_words[pair]


def _count_words_in_text(text: str, special_tokens: list[str]) -> Counter[tuple[bytes, ...]]:
    special_bytes = {token.encode("utf-8") for token in special_tokens}
    word_counts: Counter[tuple[bytes, ...]] = Counter()
    for chunk in _split_on_special_tokens(text, special_tokens):
        if not chunk:
            continue
        if chunk.encode("utf-8") in special_bytes:
            continue
        for pretoken in _pretokenize_bytes(chunk):
            word_counts[tuple(bytes([byte]) for byte in pretoken)] += 1
    return word_counts


def _pretokenize_byte_range(args: tuple[str | os.PathLike, int, int, list[str]]) -> Counter[tuple[bytes, ...]]:
    path, start, end, special_tokens = args
    with open(path, "rb") as file:
        file.seek(start)
        chunk_text = file.read(end - start).decode("utf-8", errors="ignore")
    return _count_words_in_text(chunk_text, special_tokens)


def _pretokenize_file_parallel(input_path: str | os.PathLike, special_tokens: list[str], num_workers: int) -> Counter[tuple[bytes, ...]]:
    split_token = special_tokens[0].encode("utf-8") if special_tokens else b"<|endoftext|>"
    file_size = os.path.getsize(input_path)
    target_chunk_bytes = 256 * 1024 * 1024
    num_chunks = max(num_workers, min(128, max(8, file_size // target_chunk_bytes or 1)))
    with open(input_path, "rb") as file:
        boundaries = find_chunk_boundaries(file, num_chunks, split_token)
    ranges = [
        (input_path, start, end, special_tokens)
        for start, end in zip(boundaries[:-1], boundaries[1:])
    ]
    if num_workers <= 1 or len(ranges) <= 1:
        merged: Counter[tuple[bytes, ...]] = Counter()
        for i, args in enumerate(ranges):
            print(f"pretokenize chunk {i + 1}/{len(ranges)}", flush=True)
            merged.update(_pretokenize_byte_range(args))
        return merged
    merged = Counter()
    with Pool(processes=num_workers) as pool:
        for i, partial in enumerate(pool.imap_unordered(_pretokenize_byte_range, ranges, chunksize=1), 1):
            print(f"pretokenize chunk {i}/{len(ranges)}", flush=True)
            merged.update(partial)
    return merged


def _longest_special_prefix_suffix(buffer: str, special_tokens: list[str]) -> int:
    """Length of the longest suffix of ``buffer`` that is a proper prefix of a special token."""
    longest = 0
    for token in special_tokens:
        limit = min(len(buffer), len(token) - 1)
        for size in range(limit, 0, -1):
            if token.startswith(buffer[-size:]):
                longest = max(longest, size)
                break
    return longest


def _last_pretoken_start(text: str) -> int:
    """Start index of the last GPT-2 pretoken, or 0 when the text is a single pretoken."""
    matches = list(regex.finditer(GPT2_PAT, text))
    if len(matches) <= 1:
        return 0
    return matches[-1].start()


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    num_workers: int = 1,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    word_counts = _pretokenize_file_parallel(input_path, special_tokens, num_workers)
    print(f"pretokenize done: {len(word_counts)} unique words", flush=True)

    pair_counts: Counter[tuple[bytes, bytes]] = Counter()
    pair_to_words: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = {}
    for word, count in word_counts.items():
        _add_word_pair_counts(pair_counts, word, count)
        _register_word(pair_to_words, word)

    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")

    merges: list[tuple[bytes, bytes]] = []
    merge_target = vocab_size - len(vocab)
    while len(vocab) < vocab_size and pair_counts:
        if len(merges) % 1000 == 0:
            print(f"bpe merge {len(merges)}/{merge_target}", flush=True)
        best_pair = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
        new_token = best_pair[0] + best_pair[1]
        vocab[len(vocab)] = new_token
        merges.append(best_pair)

        words_to_update = list(pair_to_words.get(best_pair, ()))
        for word in words_to_update:
            count = word_counts.pop(word)
            _unregister_word(pair_to_words, word)
            _remove_word_pair_counts(pair_counts, word, count)
            new_word = _merge_pair_in_word(word, best_pair)
            word_counts[new_word] += count
            _add_word_pair_counts(pair_counts, new_word, count)
            _register_word(pair_to_words, new_word)

    return vocab, merges


class Tokenizer:
    special_tokens: list[str]

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = list(special_tokens or [])
        self.bytes_to_id = {token_bytes: token_id for token_id, token_bytes in vocab.items()}
        self.id_to_bytes = dict(vocab)
        # Key by the pair, not by left+right. Distinct pairs can concatenate to the
        # same bytes, and a concatenated key merges the wrong pair.
        self.bpe_ranks = {(left, right): i for i, (left, right) in enumerate(merges)}
        self._special_bytes = {token.encode("utf-8") for token in self.special_tokens}

    def _bpe_encode_bytes(self, piece: bytes) -> list[int]:
        parts = [bytes([b]) for b in piece]
        while len(parts) >= 2:
            best_rank: int | None = None
            best_index: int | None = None
            for i in range(len(parts) - 1):
                rank = self.bpe_ranks.get((parts[i], parts[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_index = i
            if best_index is None:
                break
            merged = parts[best_index] + parts[best_index + 1]
            parts = parts[:best_index] + [merged] + parts[best_index + 2 :]
        return [self.bytes_to_id[part] for part in parts]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in _split_on_special_tokens(text, self.special_tokens):
            if not chunk:
                continue
            chunk_bytes = chunk.encode("utf-8")
            if chunk_bytes in self._special_bytes:
                ids.append(self.bytes_to_id[chunk_bytes])
                continue
            for pretoken in _pretokenize_bytes(chunk):
                ids.extend(self._bpe_encode_bytes(pretoken))
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.id_to_bytes[token_id] for token_id in ids).decode("utf-8", errors="replace")

    def _find_earliest_special(self, buffer: str) -> tuple[int | None, str | None]:
        earliest_index: int | None = None
        earliest_token: str | None = None
        for token in sorted(self.special_tokens, key=_token_length, reverse=True):
            index = buffer.find(token)
            if index != -1 and (earliest_index is None or index < earliest_index):
                earliest_index = index
                earliest_token = token
        return earliest_index, earliest_token

    def _yield_ready_tokens(self, buffer: str) -> Generator[int, None, str]:
        """Yield ids for a complete prefix of ``buffer`` and return the remainder.

        The remainder keeps an unfinished pretoken and any suffix that is only a
        prefix of a special token, so chunk boundaries match ``encode``.
        """
        while buffer:
            earliest_index, earliest_token = self._find_earliest_special(buffer)
            hold = _longest_special_prefix_suffix(buffer, self.special_tokens)
            # A following chunk can complete an earlier or longer special token.
            if hold and earliest_index is not None and len(buffer) - hold <= earliest_index:
                earliest_index, earliest_token = None, None
            if earliest_token is not None and earliest_index == 0:
                buffer = buffer[len(earliest_token) :]
                yield self.bytes_to_id[earliest_token.encode("utf-8")]
                continue
            if earliest_index is not None and earliest_index > 0:
                prefix = buffer[:earliest_index]
                buffer = buffer[earliest_index:]
                yield from self.encode(prefix)
                continue

            body = buffer[:-hold] if hold else buffer
            if not body:
                break

            newline_at = body.rfind("\n")
            if newline_at != -1 and newline_at + 1 < len(body) and not body[newline_at + 1].isspace():
                # A deferred special may become ordinary text. Keep the trailing
                # whitespace together until we know whether it can merge.
                emit = body[: newline_at + 1]
                buffer = buffer[len(emit) :]
                yield from self.encode(emit)
                continue

            if len(buffer) > 4096:
                end = _last_pretoken_start(body)
                if end <= 0:
                    break
                emit = body[:end]
                buffer = buffer[len(emit) :]
                yield from self.encode(emit)
                continue
            break
        return buffer

    def encode_iterable(self, iterable: Iterable[str]) -> Iterable[int]:
        buffer = ""
        for chunk in iterable:
            buffer += chunk
            buffer = yield from self._yield_ready_tokens(buffer)
        if buffer:
            yield from self.encode(buffer)

    def save(self, output_dir: str | os.PathLike) -> None:
        output_dir = os.fspath(output_dir)
        os.makedirs(output_dir, exist_ok=True)
        vocab_json = {str(token_id): list(token_bytes) for token_id, token_bytes in self.vocab.items()}
        with open(os.path.join(output_dir, "vocab.json"), "w") as f:
            json.dump(vocab_json, f)
        with open(os.path.join(output_dir, "merges.txt"), "w") as f:
            for left, right in self.merges:
                f.write(f"{left.hex()} {right.hex()}\n")
        if self.special_tokens:
            with open(os.path.join(output_dir, "special_tokens.json"), "w") as f:
                json.dump(self.special_tokens, f)

    @classmethod
    def from_files(cls, vocab_path: str | os.PathLike, merges_path: str | os.PathLike, special_tokens: list[str] | None = None):
        with open(vocab_path) as f:
            raw_vocab = json.load(f)
        vocab = {int(token_id): bytes(values) for token_id, values in raw_vocab.items()}
        merges: list[tuple[bytes, bytes]] = []
        with open(merges_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                left_hex, right_hex = line.split()
                merges.append((bytes.fromhex(left_hex), bytes.fromhex(right_hex)))
        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)
