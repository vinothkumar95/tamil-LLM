import re

tamil_regex = re.compile(r"[^\u0B80-\u0BFF\s.,!?0-9]+")  # characters to remove

cleaned = []
with open("corpus.txt", "r", encoding="utf-8") as f:
    for line in f:
        line = tamil_regex.sub("", line)
        cleaned.append(line)

with open("tamil_clean.txt", "w", encoding="utf-8") as f:
    f.writelines(cleaned)