import os
import random
import requests
from faker import Faker

# 初始化 Faker，包含中英文
fake_en = Faker('en_US')
fake_zh = Faker('zh_CN')

CORPUS_FILE = '../corpus/raw_corpus.txt'

# 1. 抓取常见英文 (目标 25%) & 技术科学 (目标 10%)
def fetch_wikipedia(title, lang='en'):
    """使用维基百科公开 API 抓取纯文本"""
    url = f"https://{lang}.wikipedia.org/w/api.php"
    params = {
        "action": "query", "prop": "extracts", "explaintext": True,
        "titles": title, "format": "json"
    }
    try:
        response = requests.get(url, params=params).json()
        pages = response['query']['pages']
        for page_id in pages:
            return pages[page_id].get('extract', '')
    except Exception as e:
        return f"Fetch error: {e}"

# 2. 收集代码片段 (目标 15%)
# def get_local_code():
#     """读取你当前项目环境中的代码文件作为真实语料"""
#     code_text = ""
#     # 可以将你当前目录下的 py, jsonl, txt 读入
#     for root, dirs, files in os.walk('../'):
#         for file in files:
#             if file.endswith(('.py', '.sh', '.json')):
#                 try:
#                     with open(os.path.join(root, file), 'r', encoding='utf-8') as f:
#                         code_text += f.read()[:2000] # 每个文件取前2000字符
#                 except:
#                     pass
#     return code_text
def get_local_code():
    """读取你当前项目环境中的代码文件作为真实语料"""
    code_text = ""
    # 可以将你当前目录下的 py, jsonl, txt 读入
    for root, dirs, files in os.walk('/home/jovyan/data/001'):  # 修改此处
        for file in files:
            if file.endswith(('.py', '.sh', '.json')):
                try:
                    with open(os.path.join(root, file), 'r', encoding='utf-8') as f:
                        code_text += f.read()[:2000] # 每个文件取前 2000 字符
                except:
                    pass
    return code_text

# 3. 生成数字与数学 (目标 10%) & 专有名词 (目标 10%)
def generate_entities_and_numbers(count=500):
    text = ""
    for _ in range(count):
        # 混合生成：姓名、公司、浮点数、日期、UUID
        text += f"{fake_en.name()}, {fake_zh.company()}, {random.uniform(-1000, 1000):.6f}, {fake_en.date()}, {fake_en.uuid4()}\n"
    return text

# 4. 生成缩写/特殊字符 (目标 15%) & 混合边界情况 (目标 5%)
def generate_edge_cases():
    edge_text = """
    # 特殊字符与缩写
    LLM API URLs: https://api.anthropic.com/v1/messages, wss://spark-api.xf-yun.com/v3.5/chat
    JSON Format: {"model": "gpt-4", "temperature": 0.7, "max_tokens": null}
    Math: $inline$E = mc^2$inline$, $$display$$\\int_0^\\infty e^{-x^2} dx = \\frac{\\sqrt{\\pi}}{2}$$display$$
    
    # 混合/边界情况
    Emoji: 🚀👨‍💻🤖✨ (Testing zero-width joiners 👨‍👩‍👧‍👦)
    中英混杂: DeepSeek-V3 模型的 Tokenizer 采用了 BPE 算法。
    Markdown: **Bold**, *Italic*, `Code`, [Link](http://example.com)
    """
    return edge_text * 10  # 复制几遍增加权重

def build_raw_corpus():
    print("开始抓取和生成多维度语料...")
    
    english_text = fetch_wikipedia("Natural_language_processing", "en") + "\n" + fetch_wikipedia("Machine_learning", "en")
    chinese_text = fetch_wikipedia("深度学习", "zh") + "\n" + fetch_wikipedia("大语言模型", "zh")
    code_text = get_local_code()
    entities_math_text = generate_entities_and_numbers(1000)
    edge_text = generate_edge_cases()
    
    # 按照大致比例拼接组合
    final_corpus = (
        english_text * 2 + "\n" +    # 常见英文/技术科学 (25% + 10%)
        code_text * 3 + "\n" +       # 代码片段 (15%)
        entities_math_text + "\n" +  # 专有名词/数字与数学 (10% + 10%)
        edge_text * 2 + "\n" +       # 缩写/特殊/边界情况 (15% + 5%)
        chinese_text * 2             # 中文文本 (10%)
    )
    
    os.makedirs(os.path.dirname(CORPUS_FILE), exist_ok=True)
    with open(CORPUS_FILE, 'w', encoding='utf-8') as f:
        f.write(final_corpus)
        
    file_size_kb = os.path.getsize(CORPUS_FILE) / 1024
    print(f"✅ 语料生成完毕！保存至: {CORPUS_FILE}")
    print(f"📊 当前语料文件大小: {file_size_kb:.2f} KB (目标为 200-400 KB)")

if __name__ == "__main__":
    build_raw_corpus()