"""Exercise chunk splitting on synthetic byte streams, without a corpus."""
from io import BytesIO
import unittest

from cs336_basics.pretokenization_example import find_chunk_boundaries


class ChunkBoundariesTests(unittest.TestCase):
    def test_first_marker_is_found_across_every_internal_read_split(self):
        marker = b"<|endoftext|>"
        size = 12_288
        guess = size // 2
        later = 11_000
        for left_bytes in range(1, len(marker)):
            with self.subTest(left_bytes=left_bytes):
                first = guess + 4096 - left_bytes
                corpus = bytearray(b"x" * size)
                corpus[first:first + len(marker)] = marker
                corpus[later:later + len(marker)] = marker
                self.assertEqual(
                    find_chunk_boundaries(BytesIO(corpus), 2, marker),
                    [0, first, size],
                )

    def test_markers_at_whole_read_boundaries_and_missing_markers(self):
        for marker in (b"|", b"<|endoftext|>"):
            with self.subTest(marker=marker):
                size = 12_288
                start = size // 2 + 4096
                corpus = bytearray(b"x" * size)
                self.assertEqual(find_chunk_boundaries(BytesIO(corpus), 2, marker), [0, size])
                corpus[start:start + len(marker)] = marker
                self.assertEqual(find_chunk_boundaries(BytesIO(corpus), 2, marker), [0, start, size])
