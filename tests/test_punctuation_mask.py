import unittest

from surgical_erase.aligners.punctuation import (
    punctuation_positions,
    punctuation_token_ids,
)


class FakeClipTokenizer:
    def __init__(self):
        self._vocab = {
            ",</w>": 1,
            "!!!</w>": 2,
            "-</w>": 3,
            "$</w>": 4,
            "ðŁĺĢ</w>": 5,
            "ä¸": 6,
            "Ń</w>": 7,
            "Ã©</w>": 8,
            "abc</w>": 9,
            "1</w>": 10,
            "ä¸Ń</w>": 11,
            "Ġ</w>": 12,
            "<|endoftext|>": 13,
        }
        self.all_special_ids = [13]

    def get_vocab(self):
        return dict(self._vocab)


class PunctuationTokenIdsTest(unittest.TestCase):
    def test_unicode_punctuation_is_identified(self):
        token_ids = punctuation_token_ids(FakeClipTokenizer())

        self.assertTrue({1, 2, 3}.issubset(token_ids))

    def test_symbols_and_whole_emoji_remain_eligible(self):
        token_ids = punctuation_token_ids(FakeClipTokenizer())

        self.assertTrue({4, 5}.isdisjoint(token_ids))

    def test_partial_utf8_fragments_are_not_identified(self):
        token_ids = punctuation_token_ids(FakeClipTokenizer())

        self.assertNotIn(6, token_ids)
        self.assertNotIn(7, token_ids)

    def test_letters_non_latin_text_digits_and_whitespace_remain(self):
        token_ids = punctuation_token_ids(FakeClipTokenizer())

        self.assertTrue({8, 9, 10, 11, 12}.isdisjoint(token_ids))

    def test_special_ids_are_always_excluded(self):
        tokenizer = FakeClipTokenizer()
        tokenizer._vocab[",</w>"] = 13

        self.assertNotIn(13, punctuation_token_ids(tokenizer))

    def test_source_offsets_classify_split_utf8_punctuation(self):
        tokenizer = FakeClipTokenizer()

        positions = punctuation_positions(
            tokenizer,
            [6, 7, 9],
            prompt="“abc",
            offsets=[(0, 1), (0, 1), (1, 4)],
        )

        self.assertEqual(positions, {0, 1})

    def test_source_offsets_keep_split_letters_and_symbols(self):
        tokenizer = FakeClipTokenizer()

        self.assertEqual(
            punctuation_positions(
                tokenizer, [6, 7, 5], prompt="中😀", offsets=[(0, 1), (0, 1), (1, 2)]
            ),
            frozenset(),
        )

    def test_offsets_are_validated(self):
        with self.assertRaisesRegex(ValueError, "supplied together"):
            punctuation_positions(FakeClipTokenizer(), [1], prompt=",")


if __name__ == "__main__":
    unittest.main()
