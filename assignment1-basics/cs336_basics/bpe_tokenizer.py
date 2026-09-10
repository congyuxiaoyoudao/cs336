import os
import pickle
from collections import defaultdict
from .pretokenization_example import pretokenize


def merge_sequence(
    sequence: bytes, 
    pair: tuple[bytes, bytes],
    new_token_id: int
) -> bytes:
    new_sequence = []
    i = 0

    while i < len(sequence):
        if (
            i < len(sequence) - 1
            and sequence[i] == pair[0]
            and sequence[i + 1] == pair[1]
        ):
            new_sequence.append(new_token_id)
            i += 2
        else:
            new_sequence.append(sequence[i])
            i += 1

    return tuple(new_sequence)


def serialize_vocab_and_merges(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    vocab_path: str | os.PathLike,
    merges_path: str | os.PathLike
) -> None:

    with open(vocab_path, 'wb') as vf:
        pickle.dump(vocab, vf)

    with open(merges_path, "wb") as mf:
        pickle.dump(merges, mf)


def unserialize_vocab_and_merges(
    vocab_path: str | os.PathLike,
    merges_path: str | os.PathLike
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    vocab = pickle.load(vocab_path)
    merges = pickle.load(merges_path)

    return (vocab, merges)


def train_bpe_naive(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Naive version for bpe training: iterate over all bytes to identify the most
    frequency byte
    """
    word_tokens = pretokenize(input_path) # eg. {(l,o,w):5, ...}

    # initialize vocab with special tokens and raw 256 byte values
    vocab = {i: bytes([i]) for i in range(256)}
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")
    next_token_id = len(vocab)

    pair_counts = {}
    for sequence, frequency in word_tokens.items():
        for pair in zip(sequence[:-1], sequence[1:]):
            pair_counts[pair] = pair_counts.get(pair, 0) + frequency # eg. (104, 101): 100

    merges = []
    while len(vocab) < vocab_size:
        best_pair = max(
            pair_counts, 
            key=lambda pair: (
                pair_counts[pair],
                vocab[pair[0]],
                vocab[pair[1]])
        )

        # merge pairs
        new_token_id = next_token_id
        vocab[new_token_id] = (vocab[best_pair[0]] + vocab[best_pair[1]])
        next_token_id += 1

        merges.append((vocab[best_pair[0]], vocab[best_pair[1]]))

        # update our pair counts
        # (104, 101): 100
        new_word_tokens = {}

        for sequence, frequency in word_tokens.items():
            new_sequence = merge_sequence(
                sequence,
                best_pair,
                new_token_id
            )
            new_word_tokens[new_sequence] = frequency
        word_tokens = new_word_tokens

        pair_counts = {}

        for sequence, frequency in word_tokens.items():
            for pair in zip(sequence[:-1], sequence[1:]):
                pair_counts[pair] = (
                    pair_counts.get(pair, 0)
                    + frequency
                )

    return (vocab, merges)


def train_bpe_indexed(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    
    """
    word_tokens = pretokenize(input_path) # eg. {(l,o,w):5, ...}

    # initialize vocab with special tokens and raw 256 byte values
    vocab = {i: bytes([i]) for i in range(256)}
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")
    next_token_id = len(vocab)

    # assign a fixed id to each word
    # create mapping from id to word sequence and frequency
    word_sequences = {}
    word_frequencies = {}
    for word_id, (sequence, frequency) in enumerate(word_tokens.items()):
        word_sequences[word_id] = sequence # eg. {0:(l,o,w), ...}
        word_frequencies[word_id] = frequency # eg. {0:100, ...}

    # initialize pair counts and mapping from pair to words that contain the pair
    pair_counts = {}
    pair_to_words = defaultdict(set) # eg. {(104, 101): {0, 1, 2}, ...}
    for word_id, sequence in word_sequences.items():
        frequency = word_frequencies[word_id]
        for pair in zip(sequence[:-1], sequence[1:]):
            pair_counts[pair] = pair_counts.get(pair, 0) + frequency # eg. (104, 101): 100
            pair_to_words[pair].add(word_id)

    merges = []
    while len(vocab) < vocab_size:
        best_pair = max(
            pair_counts, 
            key=lambda pair: (
                pair_counts[pair],
                vocab[pair[0]],
                vocab[pair[1]])
        )

        # merge pairs
        new_token_id = next_token_id
        vocab[new_token_id] = (vocab[best_pair[0]] + vocab[best_pair[1]])
        next_token_id += 1

        merges.append((vocab[best_pair[0]], vocab[best_pair[1]]))

        affected_word_ids = pair_to_words[best_pair].copy()
        for word_id in affected_word_ids:
            old_sequence = word_sequences[word_id]
            frequency = word_frequencies[word_id]

            # delete old pairs
            for pair in zip(old_sequence[:-1], old_sequence[1:]):
                pair_counts[pair] -= frequency
                if pair_counts[pair] == 0:
                    del pair_counts[pair]

                pair_to_words[pair].discard(word_id)
                if not pair_to_words[pair]:
                    del pair_to_words[pair]

            # merge
            new_sequence = merge_sequence(
                old_sequence,
                best_pair,
                new_token_id
            )
            word_sequences[word_id] = new_sequence

            # add new pair counts
            for pair in zip(new_sequence[:-1], new_sequence[1:]):
                pair_counts[pair] = pair_counts.get(pair, 0) + frequency
                pair_to_words[pair].add(word_id)

    return (vocab, merges)
