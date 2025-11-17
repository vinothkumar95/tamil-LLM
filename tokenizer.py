import sentencepiece as spm

# ===== CONFIG =====
input_file = "tamil_clean.txt"       # your Tamil text corpus
model_prefix = "tamil"          # output: tamil.model, tamil.vocab
vocab_size = 32000              # choose what you want (8k/16k/32k)
character_coverage = 1.0        # for Tamil keep 1.0
model_type = "bpe"              # or "unigram" (GPT-like uses BPE)

# ===== TRAIN =====
spm.SentencePieceTrainer.train(
    input=input_file,
    model_prefix=model_prefix,
    vocab_size=vocab_size,
    character_coverage=character_coverage,
    model_type=model_type,
    hard_vocab_limit=False,
)

print("✔ Tokenizer training complete!")
print(f"Generated files: {model_prefix}.model and {model_prefix}.vocab")
