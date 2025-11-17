import sentencepiece as spm

sp = spm.SentencePieceProcessor()
sp.load("tamil.model")

with open("tamil_clean.txt") as f, open("corpus_ids.txt", "w") as out:
    for line in f:
        line = line.strip()
        if not line:
            continue
        ids = sp.encode(line, out_type=int)
        out.write(" ".join(map(str, ids)) + "\n")
