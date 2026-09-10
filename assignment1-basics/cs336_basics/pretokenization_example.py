import os
from multiprocessing import Pool
from functools import partial
import regex as re
from typing import BinaryIO


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def process_chunk(
    file_path: str | os.PathLike, 
    start: int, 
    end: int
) -> dict[str, int]:
    """
    Process each chunk, count each token and return a dict
    """
    with open(file_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        docs = chunk.split("<|endoftext|>")

        local_counts = {}
        for doc in docs:
            for match in re.finditer(PAT, doc):
                token = match.group()
                local_counts[token] = local_counts.get(token, 0) + 1
        return local_counts


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def pretokenize(input_path: str | os.PathLike) -> dict:
    boundaries = []
    with open(input_path, "rb") as f:
        num_processes = 4 # devide the corpus into 4 parts
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    process = partial(process_chunk, input_path)
    tasks = list(zip(boundaries[:-1], boundaries[1:]))
    with Pool(processes=4) as pool:
        results = pool.starmap(process, tasks)
    
    # merge local token frequency tables
    frequency_table = {}
    for result in results:
        for token, count in result.items():
            frequency_table[token] = frequency_table.get(token, 0) + count
    
    # convert into word tokens
    word_tokens = {}
    for token, frequency in frequency_table.items():
        sequence = token.encode("utf-8")
        word_tokens[sequence] = frequency # eg. {(O, n, c, e): 100, ...}

    return word_tokens


## Usage
# with open(..., "rb") as f:
#     num_processes = 4 # devide the corpus into 4 parts
#     boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

#     The following is a serial implementation, but you can parallelize this
#     by sending each start/end pair to a set of processes.
#     for start, end in zip(boundaries[:-1], boundaries[1:]):
#         f.seek(start)
#         chunk = f.read(end - start).decode("utf-8", errors="ignore")
#         # Strip out all spetial tokens form corpus, like "<|endoftext|>"
#         docs = chunk.split("<|endoftext|>")
#         # Run pre-tokenization on your chunk and store the counts for each pre-token
#         PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""