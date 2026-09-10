from typing import Iterable, Iterator
import regex as re
from .bpe_tokenizer import unserialize_vocab_and_merges

class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        """
        Construct a tokenizer from a given 
        vocabulary, list of merges, and (optionally) a list of special tokens. This function should accept 
        the following parameters:
        vocab: dict[int, bytes]  
        merges: list[tuple[bytes, bytes]]  
        special_tokens: list[str] | None = None
        """
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens

        self.vocab_reverse = {token: id for id, token in self.vocab.items()}
        self.merge_rank = {pair: i for i, pair in enumerate(merges)}


    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        """
        Constructs and returns a Tokenizer from a serialized vocabulary and list of merges (in the 
        same format that your BPE training code output) and (optionally) a list of special tokens. 
        This method should accept the following additional parameters:
        vocab_filepath: str  
        merges_filepath: str  
        special_tokens: list[str] | None = None
        """
        vocab, merges = unserialize_vocab_and_merges(vocab_filepath, merges_filepath)
        return cls(vocab, merges, special_tokens)


    def encode(self, text: str) -> list[int]:
        """
        Encode an input text into a sequence of token IDs.
        """
        token_ids = []
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

        if self.special_tokens:
            # handle overlapping special tokens
            sorted_special_tokens = sorted(self.special_tokens, key=len, reverse=True)
            chunks = re.split(
                f"({'|'.join(map(re.escape, sorted_special_tokens))})",
                text
            )
        else:
            chunks = [text]

        for chunk in chunks:
            if self.special_tokens and chunk in self.special_tokens:
                # preserve special tokens
                token_ids.append(self.vocab_reverse[chunk.encode('utf-8')])
            else:
                # pretokenize eg. 'the cat ate' --> ['the',' cat', ' ate']
                pretokens = [match.group() for match in re.finditer(PAT, chunk)]

                # iterate all pretokens and find merges untill no merges can be found
                for pretoken in pretokens:
                    sequence = [bytes([c]) for c in pretoken.encode('utf-8')] # [b't',b'h',b'e']

                    while True:
                        best_rank = 10000000000
                        best_pos = -1

                        for i in range(len(sequence) - 1):
                            pair = (sequence[i], sequence[i+1])
                            rank = self.merge_rank.get(pair, 10000000000)

                            # find an applicable merge
                            if rank < best_rank:
                                best_rank, best_pos = rank, i
                        
                        # no more applicable merges can be found
                        if best_pos == -1:
                            break

                        # else update sequence and do next loop
                        sequence[best_pos:best_pos+2] = [
                            sequence[best_pos] + sequence[best_pos+1]
                        ]

                    # once we are done, find the corresponding id(s) in vocab
                    for token in sequence:
                        token_ids.append(self.vocab_reverse[token])

        return token_ids


    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        Given an iterable of 
        strings (e.g., a Python file handle), return a generator that lazily yields token IDs. This is
        required for memory-efficient tokenization of large files that we cannot directly load into
        memory.
        """
        for item in iterable:
            yield from self.encode(item)


    def decode(self, ids: list[int]) -> str:
        """
        Decode a sequence of token IDs into text.
        """
        tokens = [self.vocab[id] for id in ids]
        return b"".join(tokens).decode('utf-8', errors='replace')
