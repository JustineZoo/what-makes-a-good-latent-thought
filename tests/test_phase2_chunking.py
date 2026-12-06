"""Tests for Phase 2 chunking strategies: Fixed (CoLaR baseline) vs. Step-Aligned (C1)."""
from dlm.data.chunking import fixed_chunk_tokens, step_aligned_chunk_tokens


def test_chunking_properties():
    step1 = list(range(100, 108))  # 8 tokens
    step2 = list(range(200, 214))  # 14 tokens
    step3 = list(range(300, 306))  # 6 tokens
    all_tokens = step1 + step2 + step3  # 28 tokens total

    fixed_chunks = fixed_chunk_tokens(all_tokens, c=5)
    assert len(fixed_chunks) == 6
    assert fixed_chunks[1] == [105, 106, 107, 200, 201]

    aligned_chunks = step_aligned_chunk_tokens([step1, step2, step3], c_prime=10, merge_whole_steps=True)
    assert len(aligned_chunks) == 4
    assert aligned_chunks[0] == step1
    assert aligned_chunks[1] == step2[:10]
    assert aligned_chunks[2] == step2[10:]
    assert aligned_chunks[3] == step3

    for chunk in aligned_chunks:
        prefixes = set(t // 100 for t in chunk)
        assert len(prefixes) == 1, f"Chunk crosses steps: {chunk}"


def test_c1_merges_only_whole_short_steps():
    s1 = [1, 2, 3]
    s2 = [4, 5, 6, 7]
    s3 = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]  # 12 tokens > 10
    chunks = step_aligned_chunk_tokens([s1, s2, s3], c_prime=10, merge_whole_steps=True)
    assert chunks == [s1 + s2, s3[:10], s3[10:]]
    no_merge = step_aligned_chunk_tokens([s1, s2, s3], c_prime=10, merge_whole_steps=False)
    assert no_merge == [s1, s2, s3[:10], s3[10:]]
