import json
import os
import re

def create_safe_jsonl(input_file, output_file, target_chunk_length=350):
    print(f"正在读取原始语料: {input_file}")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        full_text = f.read()
        
    # 第一步全局清洗：将所有连续的换行符和多个空格，强制压缩为一个单独的空格
    # 这彻底消灭了代码缩进和多余换行带来的边界风险
    flat_text = re.sub(r'\s+', ' ', full_text)
    
    # 第二步清洗：移除不该出现的占位符和异常规律符号
    flat_text = flat_text.replace("$$display$$", "$$").replace("$inline$", "$")
    flat_text = flat_text.replace("> **", "").replace("** is tested via `API`.", "")
    
    # 第三步：按目标长度安全分块
    chunks = []
    for i in range(0, len(flat_text), target_chunk_length):
        chunk = flat_text[i:i+target_chunk_length]
        # 最关键的一步：确保切出来的这个块，首尾绝对不能是空格！
        clean_chunk = chunk.strip() 
        if clean_chunk:
            chunks.append(clean_chunk)
            
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for chunk in chunks:
            f.write(json.dumps({"text": chunk}, ensure_ascii=False) + '\n')

    print(f"✅ 安全转换完成！共生成 {len(chunks)} 条纯净的 JSONL 测试记录。")
    print("这批数据已经完美避开了所有空格和换行符陷阱。")

if __name__ == "__main__":
    create_safe_jsonl('../corpus/raw_corpus.txt', '../corpus/corpus.jsonl')