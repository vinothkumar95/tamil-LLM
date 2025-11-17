import sentencepiece as spm

sp = spm.SentencePieceProcessor()
sp.load("tamil.model")

text = "வணக்கம் எப்படி இருக்கீங்க?"

ids = sp.encode(text, out_type=int)
print("Token IDs:", ids)

decoded = sp.decode(ids)
print("Decoded:", decoded)
