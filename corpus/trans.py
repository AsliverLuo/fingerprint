import json, re

with open("raw_corpus.txt") as f:
    text = f.read()

# 移除类别标记
text = re.sub(r'=== CATEGORY:.*?===\n?', '', text)

# 按段落分块，控制块大小
CHUNK_SIZE = 400  # 字符数
chunks = []
current = ''
for para in text.split('\n\n'):
    para = para.strip()
    if not para:
        continue
    if len(current) + len(para) > CHUNK_SIZE and current:
        chunks.append(current.strip())
        current = para
    else:
        current += '\n' + para if current else para
if current.strip():
    chunks.append(current.strip())

with open("corpus/corpus.jsonl", "w") as f:
    for chunk in chunks:
        f.write(json.dumps({"text": chunk}, ensure_ascii=False) + "\n")

print(f"Generated {len(chunks)} chunks")
print(f"Avg chunk size: {sum(len(c) for c in chunks)/len(chunks):.0f} chars")