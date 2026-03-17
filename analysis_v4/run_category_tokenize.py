#!/usr/bin/env python3
"""
辅助脚本：分类别分词统计
在有 transformers/tiktoken 的环境中运行，生成每个模型在每个类别上的 token 数。
输出: analysis_v4/category_token_counts.csv
"""
import json, csv, os, sys
from pathlib import Path
from collections import defaultdict

CORPUS_JSONL = Path("corpus/corpus.jsonl")
OUTPUT = Path("analysis_v4/category_token_counts.csv")

MODELS_HF = [
    ("DeepSeek-V3",   "deepseek-ai/DeepSeek-V3"),
    ("DeepSeek-R1",   "deepseek-ai/DeepSeek-R1"),
    ("Qwen2.5-72B",   "Qwen/Qwen2.5-72B"),
    ("GLM-4-9B",      "THUDM/glm-4-9b"),
    ("Mistral-7B",    "mistralai/Mistral-7B-v0.3"),
    ("Yi-1.5-34B",    "01-ai/Yi-1.5-34B"),
    ("Baichuan2-13B", "baichuan-inc/Baichuan2-13B-Chat"),
    ("InternLM2-20B", "internlm/internlm2-20b"),
]

def main():
    # 加载语料按类别分组
    texts_by_cat = defaultdict(list)
    bytes_by_cat = {}
    with open(CORPUS_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            data = json.loads(line)
            cat = data.get("category", "unknown")
            texts_by_cat[cat].append(data["text"])
    
    categories = sorted(texts_by_cat.keys())
    for cat in categories:
        bytes_by_cat[cat] = sum(len(t.encode("utf-8")) for t in texts_by_cat[cat])
        print(f"  {cat}: {len(texts_by_cat[cat])} chunks, {bytes_by_cat[cat]:,} bytes")
    
    rows = []
    
    # HuggingFace models
    from transformers import AutoTokenizer
    HF_TOKEN = os.environ.get("HF_TOKEN", None)
    
    for model_name, repo_id in MODELS_HF:
        print(f"\n{model_name}...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True, token=HF_TOKEN)
        except Exception as e:
            print(f"  跳过: {e}")
            continue
        
        for cat in categories:
            total_tokens = 0
            for text in texts_by_cat[cat]:
                ids = tokenizer.encode(text, add_special_tokens=False)
                total_tokens += len(ids)
            
            total_bytes = bytes_by_cat[cat]
            ratio = total_tokens / total_bytes if total_bytes > 0 else 0
            rows.append({
                "model": model_name,
                "category": cat,
                "tokens": total_tokens,
                "bytes": total_bytes,
                "tokens_per_byte": f"{ratio:.4f}",
            })
            print(f"  {cat}: {total_tokens:,} tokens, {ratio:.4f} tok/byte")
        
        del tokenizer
    
    # tiktoken
    try:
        import tiktoken
        for model_name, enc_name in [("GPT-4", "cl100k_base"), ("GPT-4o", "o200k_base")]:
            print(f"\n{model_name}...")
            enc = tiktoken.get_encoding(enc_name)
            for cat in categories:
                total_tokens = sum(len(enc.encode(t)) for t in texts_by_cat[cat])
                total_bytes = bytes_by_cat[cat]
                ratio = total_tokens / total_bytes if total_bytes > 0 else 0
                rows.append({
                    "model": model_name,
                    "category": cat,
                    "tokens": total_tokens,
                    "bytes": total_bytes,
                    "tokens_per_byte": f"{ratio:.4f}",
                })
                print(f"  {cat}: {total_tokens:,} tokens, {ratio:.4f} tok/byte")
    except ImportError:
        print("tiktoken not installed, skipping GPT-4")
    
    OUTPUT.parent.mkdir(exist_ok=True)
    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "category", "tokens", "bytes", "tokens_per_byte"])
        w.writeheader()
        w.writerows(rows)
    
    print(f"\n✅ 保存到 {OUTPUT}")
    print(f"重新运行 merge_analysis_v4.py 将自动使用这些数据。")

if __name__ == "__main__":
    main()
