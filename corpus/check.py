import os

total = os.path.getsize("raw_corpus.txt")
print(f"Total size: {total/1024:.1f} KB")
assert 200*1024 <= total <= 400*1024, f"Size {total/1024:.0f}KB out of range!"

# 检查各类别占比（如果使用了类别标记）
with open("raw_corpus.txt") as f:
    content = f.read()
categories = content.split('=== CATEGORY:')
for cat in categories[1:]:
    name = cat.split('===')[0].strip()
    size = len(cat.encode('utf-8'))
    pct = size / total * 100
    print(f"  {name}: {size/1024:.1f} KB ({pct:.1f}%)")