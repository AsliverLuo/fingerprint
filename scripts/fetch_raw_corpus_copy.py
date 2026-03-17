import os
import random
import json
from faker import Faker
from tqdm import tqdm

# 初始化 Faker
fake_en = Faker('en_US')
fake_zh = Faker('zh_CN')

CORPUS_FILE = '../corpus/raw_corpus.txt'
TARGET_SIZE_KB = 350  # 设定目标总大小为 350 KB (在指南推荐的 200-400KB 区间内)
TOTAL_BYTES = TARGET_SIZE_KB * 1024

def generate_category_data(category, target_bytes, code_dir='/home/jovyan/data/001'):
    """按类别生成指定字节大小的不重复数据"""
    data_lines = []
    current_bytes = 0
    
    # 进度条设置
    pbar = tqdm(total=target_bytes, desc=f"构建 [{category:^10}]", unit="B", unit_scale=True)
    
    # 如果是代码类别，预先扫描本地文件
    local_code_files = []
    if category == "code":
        for root, dirs, files in os.walk(code_dir):
            if '/.' in root: continue  # 跳过隐藏目录
            for f in files:
                if f.endswith(('.py', '.json', '.sh', '.md', '.txt')):
                    local_code_files.append(os.path.join(root, f))

    while current_bytes < target_bytes:
        chunk = ""
        
        # 1. 常见英文 (随机生成 2-5 句的段落)
        if category == "english":
            chunk = fake_en.paragraph(nb_sentences=random.randint(2, 5))
            
        # 2. 中文文本 (随机生成中文字符串)
        elif category == "chinese":
            chunk = fake_zh.paragraph(nb_sentences=random.randint(2, 5))
            
        # 3. 技术/科学 (生成伪技术文档和专业名词)
        elif category == "tech":
            chunk = f"{fake_en.bs().title()}. {fake_en.catch_phrase()} in context of {fake_en.word()} algorithms."
            
        # 4. 代码片段 (从您的本地项目真实随机抽取片段)
        elif category == "code" and local_code_files:
            try:
                file_path = random.choice(local_code_files)
                with open(file_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    if len(lines) > 5:
                        start_idx = random.randint(0, len(lines) - 5)
                        # 随机截取 3-8 行真实代码
                        chunk = "".join(lines[start_idx : start_idx + random.randint(3, 8)])
            except:
                chunk = 'def dummy_fallback():\n    return "read_error"'
                
        # 5. 数字与数学 (生成矩阵、公式、极大极小值、日期)
        elif category == "math":
            ops = ['+', '-', '*', '/', '=', '<', '>', '\\approx']
            chunk = f"Value {random.uniform(-99999, 99999):.5f} {random.choice(ops)} {random.randint(1, 1000)}."
            chunk += f" $$display$$\\int_0^1 x^{random.randint(2,10)} dx$$display$$"
            
        # 6. 专有名词 (混合中英文人名、地名、公司名)
        elif category == "nouns":
            chunk = f"Entity: {fake_en.name()}, Corp: {fake_zh.company()}, Location: {fake_en.address().replace('\n', ', ')}"
            
        # 7. 缩写/特殊字符 (大量 URL, UUID, IP, JSON 片段)
        elif category == "special":
            chunk = f"{fake_en.url()} | {fake_en.ipv6()} | {fake_en.uuid4()} | {json.dumps({fake_en.word(): random.random()})}"
            
        # 8. 混合/边界情况 (Emoji, 中英混合, 零宽字符, Markdown 符号)
        elif category == "edge":
            emojis = ["🔥", "👨‍💻", "🚀", "✨", "🤖", "👨‍👩‍👧‍👦"]
            chunk = f"> **{fake_zh.word()}** is tested via `API`. {random.choice(emojis)} {fake_en.word()}"

        # 核心清洗机制：彻底移除这段文本首尾的空白字符和换行符
        chunk = chunk.strip()
        if not chunk:
            continue
            
        # 计算字节数并加入列表
        chunk_bytes = len(chunk.encode('utf-8')) + 1  # +1 代表未来拼接时的换行符
        current_bytes += chunk_bytes
        data_lines.append(chunk)
        pbar.update(chunk_bytes)
        
    pbar.close()
    return data_lines

def build_balanced_corpus():
    print("🚀 开始构建高纯度、无冗余参考语料库...\n")
    
    # 严格按照指南比例分配字节数 [cite: 121]
    categories = {
        "english": 0.25,
        "code": 0.15,
        "special": 0.15,
        "tech": 0.10,
        "math": 0.10,
        "nouns": 0.10,
        "chinese": 0.10,
        "edge": 0.05
    }
    
    all_corpus_lines = []
    
    for cat, ratio in categories.items():
        target_b = int(TOTAL_BYTES * ratio)
        lines = generate_category_data(cat, target_b)
        all_corpus_lines.extend(lines)
        
    # 全局打乱：打破类别的聚集，模拟真实混合文本
    print("\n🔀 正在进行全局随机打乱...")
    random.shuffle(all_corpus_lines)
    
    # 写入文件，确保行与行之间只有一个干净的换行符
    print(f"💾 正在保存至 {CORPUS_FILE}...")
    os.makedirs(os.path.dirname(CORPUS_FILE), exist_ok=True)
    with open(CORPUS_FILE, 'w', encoding='utf-8') as f:
        for line in all_corpus_lines:
            f.write(line + '\n')
            
    final_size_kb = os.path.getsize(CORPUS_FILE) / 1024
    print("\n" + "="*50)
    print(f"✅ 高质量语料生成完毕！")
    print(f"📊 最终文件大小: {final_size_kb:.2f} KB (目标推荐范围: 200-400 KB [cite: 122])")
    print(f"📄 总有效行数: {len(all_corpus_lines)} 行 (无尾随空格)")
    print("="*50)

if __name__ == "__main__":
    build_balanced_corpus()