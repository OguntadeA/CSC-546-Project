from datasketch import MinHash

def create_minhash(shingles, num_perm=128, seed=1):
    minhash = MinHash(num_perm=num_perm, seed=seed)

    for shingle in sorted(shingles):
        shingle_text = " ".join(shingle)
        minhash.update(shingle_text.encode("utf-8"))

    return minhash