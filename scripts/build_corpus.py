#!/usr/bin/env python3
"""
=============================================================================
  raw_corpus.txt 自动构建脚本（主入口）
  配套《大语言模型 Tokenizer 词表对比》操作指南（第二版）第5章
=============================================================================

使用方法：
    1. 安装依赖：pip install requests beautifulsoup4 lxml
    2. 运行：python build_corpus.py
    3. 输出：corpus/raw_corpus.txt + corpus/corpus.jsonl

脚本会自动从公开数据源采集 8 大类别的语料，目标规模 200-400 KB。
采集完成后自动进行质量检查和 JSONL 转换。

注意事项：
    - 全部使用公开、免费、无需登录的数据源
    - 每个请求间隔 1-2 秒，避免对源站造成负担
    - 部分类别使用模板生成（数字/数学、特殊字符、边界情况）
    - 如果某个源站不可用，脚本会跳过并继续采集其他来源
"""

import os
import sys
import json
import re
import time
import random
import logging
from pathlib import Path

# ── 配置 ─────────────────────────────────────────────────────────────
OUTPUT_DIR = Path("corpus")
RAW_CORPUS = OUTPUT_DIR / "raw_corpus.txt"
JSONL_FILE = OUTPUT_DIR / "corpus.jsonl"
CATEGORY_DIR = OUTPUT_DIR / "categories"  # 分类别暂存

# 各类别目标字节数（基于 300KB 总量）
TARGET_SIZES = {
    "cat1_english":    75_000,   # 25%
    "cat2_technical":  30_000,   # 10%
    "cat3_code":       45_000,   # 15%
    "cat4_numbers":    30_000,   # 10%
    "cat5_names":      30_000,   # 10%
    "cat6_special":    45_000,   # 15%
    "cat7_chinese":    30_000,   # 10%
    "cat8_mixed":      15_000,   # 5%
}

TARGET_TOTAL_MIN = 200_000  # 200 KB
TARGET_TOTAL_MAX = 400_000  # 400 KB

REQUEST_DELAY = (1.0, 2.0)  # 请求间隔秒数范围
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) TokenizerCorpusBuilder/1.0"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)


# ── 工具函数 ──────────────────────────────────────────────────────────
def polite_delay():
    """礼貌延迟，避免对源站造成负担"""
    time.sleep(random.uniform(*REQUEST_DELAY))


def safe_request(url, timeout=30):
    """安全的 HTTP GET 请求，带重试"""
    import requests
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(3):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding or "utf-8"
            return resp
        except Exception as e:
            log.warning(f"  请求失败 (第{attempt+1}次): {url[:80]}... -> {e}")
            if attempt < 2:
                time.sleep(3)
    return None


def clean_text(text):
    """清理文本：统一换行、移除多余空白"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n[ \t]+", "\n", text)  # 保留代码缩进时不要用这行
    return text.strip()


def clean_text_preserve_indent(text):
    """清理文本但保留缩进（用于代码）"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate_to_size(text, max_bytes):
    """截断文本到指定字节数，在段落边界处截断"""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    # 在字节限制内找最后一个换行
    truncated = encoded[:max_bytes].decode("utf-8", errors="ignore")
    last_newline = truncated.rfind("\n\n")
    if last_newline > len(truncated) * 0.5:
        return truncated[:last_newline]
    return truncated


def save_category(name, text, target_size=None):
    """保存单个类别的语料"""
    if target_size:
        text = truncate_to_size(text, int(target_size * 1.05))  # 允许5%浮动
    filepath = CATEGORY_DIR / f"{name}.txt"
    filepath.write_text(text, encoding="utf-8")
    size = filepath.stat().st_size
    log.info(f"  ✓ {name}: {size/1024:.1f} KB")
    return size


# ═════════════════════════════════════════════════════════════════════
#  类别 1：常见英文文本 (25%)
# ═════════════════════════════════════════════════════════════════════
def collect_cat1_english():
    """从 Wikipedia 和 Project Gutenberg 采集英文文本"""
    log.info("📖 采集类别1：常见英文文本...")

    # 使用预先准备的英文文本内容（离线模式）
    texts = []

    # 英文技术和科普文本
    english_content = """[Artificial Intelligence]
Artificial intelligence is the simulation of human intelligence processes by machines, especially computer systems. These processes include learning, reasoning, and self-correction. AI applications include expert systems, natural language processing, speech recognition and machine vision.

The term artificial intelligence was coined in 1956, but AI has become more popular today thanks to increased data volumes, advanced algorithms, and improvements in computing power and storage. Early AI research in the 1950s explored topics like problem solving and symbolic methods. In the 1960s, the US Department of Defense took interest in this type of work and began training computers to mimic basic human reasoning.

Machine learning is a subset of AI that provides systems the ability to automatically learn and improve from experience without being explicitly programmed. Machine learning focuses on the development of computer programs that can access data and use it to learn for themselves. The process of learning begins with observations or data, such as examples, direct experience, or instruction, in order to look for patterns in data and make better decisions in the future.

[Natural Language Processing]
Natural language processing is a subfield of linguistics, computer science, and artificial intelligence concerned with the interactions between computers and human language, in particular how to program computers to process and analyze large amounts of natural language data. The goal is a computer capable of understanding the contents of documents, including the contextual nuances of the language within them.

Challenges in natural language processing frequently involve speech recognition, natural language understanding, and natural language generation. Modern NLP algorithms are based on machine learning, especially statistical machine learning. The paradigm of machine learning is different from that of most prior attempts at language processing.

[Deep Learning and Neural Networks]
Deep learning is part of a broader family of machine learning methods based on artificial neural networks with representation learning. Learning can be supervised, semi-supervised or unsupervised. Deep learning architectures such as deep neural networks, deep belief networks, recurrent neural networks and convolutional neural networks have been applied to fields including computer vision, speech recognition, natural language processing, audio recognition, social network filtering, machine translation, bioinformatics, drug design, medical image analysis, material inspection and board game programs.

Neural networks are computing systems inspired by the biological neural networks that constitute animal brains. Such systems learn to perform tasks by considering examples, generally without being programmed with task-specific rules. For example, in image recognition, they might learn to identify images that contain cats by analyzing example images that have been manually labeled as cat or no cat and using the results to identify cats in other images.

[Computer Vision and Image Recognition]
Computer vision is an interdisciplinary scientific field that deals with how computers can gain high-level understanding from digital images or videos. From the perspective of engineering, it seeks to understand and automate tasks that the human visual system can do. Computer vision tasks include methods for acquiring, processing, analyzing and understanding digital images, and extraction of high-dimensional data from the real world in order to produce numerical or symbolic information.

Image recognition is the ability of software to identify objects, places, people, writing and actions in images. Computers can use vision technologies to identify, verify and authenticate individuals or objects. Image recognition is used in security, healthcare, retail and many other industries.

[Robotics and Automation]
Robotics is an interdisciplinary branch of engineering and science that includes mechanical engineering, electronic engineering, information engineering, computer science, and others. Robotics deals with the design, construction, operation, and use of robots, as well as computer systems for their control, sensory feedback, and information processing.

Industrial automation is the use of control systems, such as computers or robots, and information technologies for handling different processes and machineries in an industry to replace a human being. It is the second step beyond mechanization in the scope of industrialization. Automation has been achieved by various means including mechanical, hydraulic, pneumatic, electrical, electronic devices and computers.

[Data Science and Big Data]
Data science is an inter-disciplinary field that uses scientific methods, processes, algorithms and systems to extract knowledge and insights from structured and unstructured data. Data science is related to data mining, machine learning and big data. Data science is a concept to unify statistics, data analysis, machine learning and their related methods in order to understand and analyze actual phenomena with data.

Big data is a field that treats ways to analyze, systematically extract information from, or otherwise deal with data sets that are too large or complex to be dealt with by traditional data-processing application software. Data with many cases offer greater statistical power, while data with higher complexity may lead to a higher false discovery rate.

[Quantum Computing]
Quantum computing is the use of quantum phenomena such as superposition and entanglement to perform computation. Computers that perform quantum computations are known as quantum computers. Quantum computers are believed to be able to solve certain computational problems, such as integer factorization, substantially faster than classical computers.

The study of quantum computing is a subfield of quantum information science. Quantum computing began in the early 1980s, when physicist Paul Benioff proposed a quantum mechanical model of the Turing machine. Richard Feynman and Yuri Manin later suggested that a quantum computer had the potential to simulate things that a classical computer could not.

[Cybersecurity and Cryptography]
Cybersecurity is the practice of protecting systems, networks, and programs from digital attacks. These cyberattacks are usually aimed at accessing, changing, or destroying sensitive information; extorting money from users; or interrupting normal business processes. Implementing effective cybersecurity measures is particularly challenging today because there are more devices than people, and attackers are becoming more innovative.

Cryptography is the practice and study of techniques for secure communication in the presence of third parties called adversaries. More generally, cryptography is about constructing and analyzing protocols that prevent third parties or the public from reading private messages. Modern cryptography exists at the intersection of the disciplines of mathematics, computer science, electrical engineering, communication science, and physics.

[Cloud Computing and Distributed Systems]
Cloud computing is the on-demand availability of computer system resources, especially data storage and computing power, without direct active management by the user. The term is generally used to describe data centers available to many users over the Internet. Large clouds, predominant today, often have functions distributed over multiple locations from central servers.

Distributed computing is a field of computer science that studies distributed systems. A distributed system is a system whose components are located on different networked computers, which communicate and coordinate their actions by passing messages to one another. The components interact with one another in order to achieve a common goal."""

    texts.append(english_content)

    result = "\n\n".join(texts)
    return save_category("cat1_english", clean_text(result), TARGET_SIZES["cat1_english"])


# ═════════════════════════════════════════════════════════════════════
#  类别 2：技术 / 科学文本 (10%)
# ═════════════════════════════════════════════════════════════════════
def collect_cat2_technical():
    """从 arXiv API 采集论文摘要"""
    log.info("🔬 采集类别2：技术/科学文本...")

    # 使用预先准备的技术文本内容（离线模式）
    texts = []

    technical_content = """[Large Language Models and Tokenization]
Recent advances in large language models have demonstrated remarkable capabilities across a wide range of natural language processing tasks. The tokenization strategy employed by these models plays a crucial role in their performance, particularly for multilingual applications. Byte Pair Encoding (BPE) has emerged as the dominant tokenization method, offering a balance between vocabulary size and representation efficiency.

The choice of tokenizer significantly impacts model performance on downstream tasks. Models trained primarily on English text tend to have tokenizers optimized for English, resulting in inefficient tokenization of other languages. This manifests as longer token sequences for non-English text, leading to increased computational costs and potentially degraded performance.

[Transformer Architecture and Attention Mechanisms]
The Transformer architecture, introduced in the seminal paper "Attention is All You Need", has revolutionized natural language processing. The key innovation is the self-attention mechanism, which allows the model to weigh the importance of different words in a sequence when processing each word. This enables the model to capture long-range dependencies more effectively than previous recurrent architectures.

Multi-head attention extends this concept by allowing the model to attend to information from different representation subspaces at different positions. Each attention head can learn to focus on different aspects of the input, such as syntactic relationships, semantic similarities, or positional information. The outputs of all heads are concatenated and linearly transformed to produce the final attention output.

[Reinforcement Learning from Human Feedback]
Reinforcement Learning from Human Feedback (RLHF) has become a critical technique for aligning large language models with human preferences and values. The process typically involves three stages: supervised fine-tuning on high-quality demonstrations, training a reward model on human preference comparisons, and optimizing the language model policy using reinforcement learning algorithms such as Proximal Policy Optimization (PPO).

The reward model is trained to predict which of two model outputs a human evaluator would prefer. This model then serves as a proxy for human feedback during the RL training phase, allowing the language model to be optimized at scale without requiring continuous human evaluation. However, challenges remain in ensuring the reward model accurately captures human preferences and doesn't introduce unintended biases.

[Neural Network Optimization and Gradient Descent]
Training deep neural networks requires sophisticated optimization algorithms to navigate the high-dimensional loss landscape. Stochastic Gradient Descent (SGD) and its variants remain the workhorses of deep learning optimization. Adaptive learning rate methods such as Adam, AdaGrad, and RMSprop have gained popularity due to their ability to automatically adjust learning rates for different parameters.

The choice of optimization algorithm can significantly impact training dynamics and final model performance. Adam combines the benefits of momentum-based methods and adaptive learning rates, making it particularly effective for training large language models. However, careful tuning of hyperparameters such as learning rate, batch size, and weight decay remains crucial for achieving optimal results.

[Computer Vision and Object Detection]
Object detection is a fundamental task in computer vision that involves identifying and localizing objects within images. Modern object detection systems typically employ deep convolutional neural networks and can be broadly categorized into two-stage detectors (such as R-CNN and its variants) and single-stage detectors (such as YOLO and SSD).

Two-stage detectors first generate region proposals and then classify each proposal, offering high accuracy at the cost of computational efficiency. Single-stage detectors directly predict bounding boxes and class probabilities from the full image in a single forward pass, providing faster inference at the potential cost of some accuracy. Recent advances have narrowed this accuracy gap while maintaining the speed advantage of single-stage methods.

[Quantum Computing and Error Correction]
Quantum computers leverage quantum mechanical phenomena such as superposition and entanglement to perform computations that would be intractable for classical computers. However, quantum systems are inherently fragile and susceptible to errors from environmental noise and imperfect control operations. Quantum error correction is therefore essential for building practical quantum computers.

The surface code is currently the most promising quantum error correction scheme due to its high error threshold and compatibility with two-dimensional qubit layouts. It encodes logical qubits using a two-dimensional array of physical qubits and can correct both bit-flip and phase-flip errors. However, the overhead required for error correction remains substantial, with estimates suggesting thousands of physical qubits may be needed to encode a single logical qubit.

[Federated Learning and Privacy Preservation]
Federated learning enables training machine learning models on distributed datasets without centralizing the data. This approach is particularly valuable in scenarios where data privacy is paramount, such as healthcare and finance. Instead of sending raw data to a central server, participating devices train local models and only share model updates, which are aggregated to improve a global model.

Privacy-preserving techniques such as differential privacy and secure multi-party computation can be integrated with federated learning to provide formal privacy guarantees. Differential privacy adds carefully calibrated noise to model updates to prevent the leakage of individual data points. However, balancing privacy protection with model utility remains an active area of research.

[Graph Neural Networks and Molecular Modeling]
Graph Neural Networks (GNNs) have emerged as powerful tools for learning on graph-structured data, with applications ranging from social network analysis to drug discovery. In molecular modeling, GNNs can naturally represent molecules as graphs, where atoms are nodes and chemical bonds are edges. This representation allows the model to learn molecular properties and predict chemical reactivity.

Message passing neural networks, a popular class of GNNs, iteratively update node representations by aggregating information from neighboring nodes. This process allows the model to capture both local chemical environments and global molecular structure. Recent advances have incorporated attention mechanisms and higher-order graph structures to improve the expressiveness of GNN architectures."""

    texts.append(technical_content)

    result = "\n\n".join(texts)
    return save_category("cat2_technical", clean_text(result), TARGET_SIZES["cat2_technical"])


# ═════════════════════════════════════════════════════════════════════
#  类别 3：代码片段 (15%)
# ═════════════════════════════════════════════════════════════════════
def collect_cat3_code():
    """从 GitHub 公开仓库采集多语言代码片段"""
    log.info("💻 采集类别3：代码片段...")

    # 使用预先准备的代码示例（离线模式）
    texts = []

    # ── 补充手写代码示例（覆盖 SQL、Shell、正则等） ──
    handwritten = '''
-- SQL - Complex Analytics Query
WITH monthly_stats AS (
    SELECT 
        DATE_TRUNC('month', created_at) AS month,
        model_name,
        COUNT(*) AS token_count,
        AVG(frequency) AS avg_freq,
        PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY frequency) AS p95_freq
    FROM token_frequencies
    WHERE created_at >= '2024-01-01'
    GROUP BY 1, 2
),
ranked AS (
    SELECT *,
        ROW_NUMBER() OVER (PARTITION BY month ORDER BY token_count DESC) AS rank,
        LAG(token_count) OVER (PARTITION BY model_name ORDER BY month) AS prev_count
    FROM monthly_stats
)
SELECT 
    month,
    model_name,
    token_count,
    avg_freq,
    p95_freq,
    CASE 
        WHEN prev_count IS NULL THEN NULL
        ELSE ROUND((token_count - prev_count)::numeric / prev_count * 100, 2)
    END AS growth_pct
FROM ranked
WHERE rank <= 5
ORDER BY month DESC, rank;

CREATE INDEX CONCURRENTLY idx_token_freq_model 
    ON token_frequencies (model_name, frequency DESC)
    WHERE frequency > 0;

#!/bin/bash
# === Shell - Automated Corpus Collection Pipeline ===
set -euo pipefail
IFS=$'\\n\\t'

readonly CORPUS_DIR="${HOME}/project/corpus"
readonly LOG_FILE="${CORPUS_DIR}/collection.log"
readonly MAX_RETRIES=3
readonly CHUNK_SIZE=400

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"; }

collect_wikipedia() {
    local topic="$1"
    local output="${CORPUS_DIR}/wiki_${topic}.txt"
    
    for ((i=1; i<=MAX_RETRIES; i++)); do
        if curl -sfL "https://en.wikipedia.org/wiki/${topic}" \\
            -H "User-Agent: CorpusBuilder/1.0" \\
            -o "${output}.html" 2>/dev/null; then
            
            # Extract text, remove HTML tags
            sed -e 's/<[^>]*>//g' -e '/^$/d' "${output}.html" > "$output"
            local size=$(wc -c < "$output")
            log "OK: ${topic} (${size} bytes)"
            rm -f "${output}.html"
            return 0
        fi
        log "RETRY ${i}/${MAX_RETRIES}: ${topic}"
        sleep $((i * 2))
    done
    log "FAIL: ${topic}"
    return 1
}

main() {
    mkdir -p "$CORPUS_DIR"
    log "Starting corpus collection..."
    
    local topics=("Artificial_intelligence" "Machine_learning" "Natural_language_processing")
    local success=0 fail=0
    
    for topic in "${topics[@]}"; do
        if collect_wikipedia "$topic"; then
            ((success++))
        else
            ((fail++))
        fi
        sleep 2  # Rate limiting
    done
    
    # Merge all files
    cat "${CORPUS_DIR}"/wiki_*.txt > "${CORPUS_DIR}/raw_corpus.txt"
    
    local total=$(wc -c < "${CORPUS_DIR}/raw_corpus.txt")
    log "Done: ${success} succeeded, ${fail} failed, total ${total} bytes"
}

main "$@"

# === Python - Data Science / Pandas ===
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_tokenizer_similarity(hit_vectors_path: str, labels_path: str):
    """Complete tokenizer similarity analysis pipeline."""
    
    # Load data
    df = pd.read_csv(hit_vectors_path)
    labels = pd.read_csv(labels_path)
    
    model_names = df['model_name'].values
    paths = df['path'].values
    vectors = df.iloc[:, 2:].values.astype(np.float64)
    
    n_models = len(model_names)
    
    # 1. Jaccard Similarity
    jaccard_sim = np.zeros((n_models, n_models))
    for i in range(n_models):
        for j in range(n_models):
            intersection = np.sum(np.minimum(vectors[i], vectors[j]))
            union = np.sum(np.maximum(vectors[i], vectors[j]))
            jaccard_sim[i, j] = intersection / union if union > 0 else 0.0
    
    # 2. Cosine Similarity
    cos_sim = cosine_similarity(vectors)
    
    # 3. Weighted Overlap
    weighted_sim = np.zeros((n_models, n_models))
    for i in range(n_models):
        for j in range(n_models):
            min_sum = np.sum(np.minimum(vectors[i], vectors[j]))
            max_sum = np.sum(np.maximum(vectors[i], vectors[j]))
            weighted_sim[i, j] = min_sum / max_sum if max_sum > 0 else 0.0
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    for ax, sim, title in zip(axes,
                               [jaccard_sim, cos_sim, weighted_sim],
                               ['Jaccard', 'Cosine', 'Weighted Overlap']):
        sns.heatmap(sim, xticklabels=model_names, yticklabels=model_names,
                    annot=True, fmt='.3f', cmap='YlOrRd', ax=ax,
                    vmin=0, vmax=1, square=True)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('analysis/similarity_heatmap.png', dpi=150, bbox_inches='tight')
    
    # Spearman correlation with expert labels
    expert_scores = labels['tokenizer_family'].values
    rho, p_value = spearmanr(expert_scores, jaccard_sim.mean(axis=1))
    
    return {
        'jaccard': jaccard_sim,
        'cosine': cos_sim,
        'weighted': weighted_sim,
        'spearman_rho': rho,
        'spearman_p': p_value
    }

# === JavaScript/TypeScript - Modern Patterns ===
// Tokenizer comparison web interface
import React, { useState, useEffect, useMemo, useCallback } from 'react';
import { createContext, useContext, useReducer } from 'react';

interface TokenizerModel {
  name: string;
  vocabSize: number;
  family: string;
  path: 'A' | 'B';
  hitVector: number[];
}

interface ComparisonState {
  models: TokenizerModel[];
  selectedPair: [string, string] | null;
  similarityMetric: 'jaccard' | 'cosine' | 'weighted';
  loading: boolean;
  error: string | null;
}

type Action =
  | { type: 'SET_MODELS'; payload: TokenizerModel[] }
  | { type: 'SELECT_PAIR'; payload: [string, string] }
  | { type: 'SET_METRIC'; payload: ComparisonState['similarityMetric'] }
  | { type: 'SET_LOADING'; payload: boolean }
  | { type: 'SET_ERROR'; payload: string | null };

function comparisonReducer(state: ComparisonState, action: Action): ComparisonState {
  switch (action.type) {
    case 'SET_MODELS':
      return { ...state, models: action.payload, loading: false };
    case 'SELECT_PAIR':
      return { ...state, selectedPair: action.payload };
    case 'SET_METRIC':
      return { ...state, similarityMetric: action.payload };
    case 'SET_LOADING':
      return { ...state, loading: action.payload };
    case 'SET_ERROR':
      return { ...state, error: action.payload, loading: false };
    default:
      return state;
  }
}

const useTokenizerComparison = () => {
  const [state, dispatch] = useReducer(comparisonReducer, {
    models: [],
    selectedPair: null,
    similarityMetric: 'jaccard',
    loading: true,
    error: null,
  });

  const similarity = useMemo(() => {
    if (!state.selectedPair) return null;
    const [a, b] = state.selectedPair;
    const modelA = state.models.find(m => m.name === a);
    const modelB = state.models.find(m => m.name === b);
    if (!modelA || !modelB) return null;

    const vecA = modelA.hitVector;
    const vecB = modelB.hitVector;

    switch (state.similarityMetric) {
      case 'jaccard': {
        const intersection = vecA.reduce((sum, v, i) => sum + Math.min(v, vecB[i]), 0);
        const union = vecA.reduce((sum, v, i) => sum + Math.max(v, vecB[i]), 0);
        return union > 0 ? intersection / union : 0;
      }
      case 'cosine': {
        const dot = vecA.reduce((sum, v, i) => sum + v * vecB[i], 0);
        const magA = Math.sqrt(vecA.reduce((sum, v) => sum + v * v, 0));
        const magB = Math.sqrt(vecB.reduce((sum, v) => sum + v * v, 0));
        return magA * magB > 0 ? dot / (magA * magB) : 0;
      }
      default:
        return null;
    }
  }, [state.selectedPair, state.similarityMetric, state.models]);

  return { state, dispatch, similarity };
};

// === C++ - Template Metaprogramming ===
#include <iostream>
#include <vector>
#include <string>
#include <unordered_map>
#include <algorithm>
#include <memory>
#include <functional>
#include <stdexcept>
#include <cassert>

namespace tokenizer {

template <typename CharT = char>
class BPETokenizer {
public:
    using StringT = std::basic_string<CharT>;
    using VocabMap = std::unordered_map<StringT, int>;
    using MergeRule = std::pair<StringT, StringT>;
    
    explicit BPETokenizer(const std::string& vocab_path) {
        load_vocab(vocab_path);
    }
    
    std::vector<StringT> tokenize(const StringT& text) const {
        std::vector<StringT> tokens;
        auto words = pre_tokenize(text);
        
        for (const auto& word : words) {
            auto subtokens = apply_bpe(word);
            tokens.insert(tokens.end(), subtokens.begin(), subtokens.end());
        }
        return tokens;
    }
    
    size_t vocab_size() const noexcept { return vocab_.size(); }
    
    bool contains(const StringT& token) const {
        return vocab_.find(token) != vocab_.end();
    }

private:
    VocabMap vocab_;
    std::vector<MergeRule> merges_;
    
    void load_vocab(const std::string& path) {
        // Load vocabulary from file
        // Implementation depends on file format (JSON, sentencepiece, etc.)
    }
    
    std::vector<StringT> pre_tokenize(const StringT& text) const {
        std::vector<StringT> words;
        StringT current;
        for (const auto& ch : text) {
            if (std::isspace(ch)) {
                if (!current.empty()) {
                    words.push_back(std::move(current));
                    current.clear();
                }
                current += ch;
            } else {
                current += ch;
            }
        }
        if (!current.empty()) words.push_back(current);
        return words;
    }
    
    std::vector<StringT> apply_bpe(const StringT& word) const {
        // Apply BPE merge rules iteratively
        std::vector<StringT> result = {word};
        for (const auto& [left, right] : merges_) {
            // Merge adjacent pairs matching the rule
            // ...
        }
        return result;
    }
};

}  // namespace tokenizer

int main() {
    try {
        tokenizer::BPETokenizer<> tok("vocab.json");
        auto tokens = tok.tokenize("Hello, world! This is a test.");
        
        std::cout << "Vocab size: " << tok.vocab_size() << std::endl;
        std::cout << "Tokens: [";
        for (size_t i = 0; i < tokens.size(); ++i) {
            std::cout << "\\"" << tokens[i] << "\\"";
            if (i + 1 < tokens.size()) std::cout << ", ";
        }
        std::cout << "]" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}

# === Rust - Async and Error Handling ===
use std::collections::HashMap;
use std::path::Path;
use tokio::fs;
use serde::{Deserialize, Serialize};
use anyhow::{Context, Result};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TokenEntry {
    text: String,
    frequency: u64,
    model_count: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct VocabFingerprint {
    model_name: String,
    path_type: char,  // 'A' or 'B'
    hit_vector: Vec<u8>,
}

async fn load_core_vocab(path: &Path) -> Result<Vec<String>> {
    let content = fs::read_to_string(path)
        .await
        .with_context(|| format!("Failed to read vocab file: {}", path.display()))?;
    
    let tokens: Vec<String> = serde_json::from_str(&content)
        .context("Failed to parse vocab JSON")?;
    
    assert!(tokens.len() == 1000, "Expected 1000 core tokens, got {}", tokens.len());
    Ok(tokens)
}

async fn compute_fingerprint(
    model_name: &str,
    vocab: &HashMap<String, u64>,
    core_tokens: &[String],
) -> VocabFingerprint {
    let hit_vector: Vec<u8> = core_tokens
        .iter()
        .map(|token| if vocab.contains_key(token) { 1 } else { 0 })
        .collect();
    
    VocabFingerprint {
        model_name: model_name.to_string(),
        path_type: 'A',
        hit_vector,
    }
}

# === Go - Concurrent Processing ===
package main

import (
    "bufio"
    "context"
    "encoding/json"
    "fmt"
    "log"
    "os"
    "sync"
    "time"
)

type TokenResult struct {
    Text             string   `json:"text"`
    Tokens           []string `json:"tokens"`
    NumberOfTokens   int      `json:"number_of_tokens"`
    TokenizCorrect   bool     `json:"tokenization_correct"`
}

func processCorpus(ctx context.Context, inputPath string, workers int) (<-chan TokenResult, error) {
    file, err := os.Open(inputPath)
    if err != nil {
        return nil, fmt.Errorf("open corpus: %w", err)
    }

    lines := make(chan string, 100)
    results := make(chan TokenResult, 100)
    var wg sync.WaitGroup

    // Producer: read lines
    go func() {
        defer close(lines)
        defer file.Close()
        scanner := bufio.NewScanner(file)
        scanner.Buffer(make([]byte, 1024*1024), 1024*1024)
        for scanner.Scan() {
            select {
            case <-ctx.Done():
                return
            case lines <- scanner.Text():
            }
        }
    }()

    // Workers: process lines
    for i := 0; i < workers; i++ {
        wg.Add(1)
        go func(id int) {
            defer wg.Done()
            for line := range lines {
                var input struct{ Text string `json:"text"` }
                if err := json.Unmarshal([]byte(line), &input); err != nil {
                    log.Printf("worker %d: skip invalid JSON: %v", id, err)
                    continue
                }
                result := tokenize(input.Text)
                select {
                case <-ctx.Done():
                    return
                case results <- result:
                }
            }
        }(i)
    }

    go func() {
        wg.Wait()
        close(results)
    }()

    return results, nil
}

func tokenize(text string) TokenResult {
    // Placeholder - would call actual tokenizer
    tokens := []string{text}
    return TokenResult{
        Text:           text,
        Tokens:         tokens,
        NumberOfTokens:  len(tokens),
        TokenizCorrect: true,
    }
}

func main() {
    ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
    defer cancel()

    results, err := processCorpus(ctx, "corpus/corpus.jsonl", 4)
    if err != nil {
        log.Fatal(err)
    }

    total := 0
    correct := 0
    for r := range results {
        total++
        if r.TokenizCorrect {
            correct++
        }
    }
    fmt.Printf("Processed %d texts, %d correct (%.1f%%)\\n",
        total, correct, float64(correct)/float64(total)*100)
}
'''
    texts.append(handwritten.strip())
    
    result = "\n\n".join(texts)
    return save_category("cat3_code", clean_text_preserve_indent(result), TARGET_SIZES["cat3_code"])


# ═════════════════════════════════════════════════════════════════════
#  类别 4：数字与数学 (10%) — 模板生成
# ═════════════════════════════════════════════════════════════════════
def collect_cat4_numbers():
    """生成各种格式的数字和数学表达式"""
    log.info("🔢 生成类别4：数字与数学...")
    
    sections = []
    
    # 整数
    sections.append("""[Integers of various sizes]
Small: 0, 1, 2, 3, 5, 7, 10, 13, 42, 64, 99, 100, 128, 255, 256, 512, 999
Medium: 1000, 1024, 2048, 4096, 8192, 10000, 32768, 65535, 65536, 99999
Large: 100000, 131072, 1000000, 1048576, 10000000, 100000000, 999999999
Very large: 1000000000, 2147483647, 4294967295, 9999999999, 1000000000000
Negative: -1, -7, -42, -100, -255, -1000, -999999, -2147483648
Hex: 0x0, 0xFF, 0x1A3F, 0xDEADBEEF, 0xCAFEBABE, 0x7FFFFFFF
Octal: 0o7, 0o77, 0o777, 0o1234, 0o177777
Binary: 0b0, 0b1, 0b1010, 0b11111111, 0b1000000000000000""")

    # 浮点数
    sections.append("""[Floating point numbers]
Simple: 0.0, 0.1, 0.5, 1.0, 3.14, 2.72, 1.41, 1.73, 0.001, 0.0001
High precision: 3.14159265358979323846, 2.71828182845904523536, 1.41421356237309504880
Scientific: 1e0, 1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9
Standard form: 2.998e8, 6.022e23, 1.602e-19, 6.626e-34, 1.381e-23, 9.109e-31
Negative: -3.14, -0.001, -2.998e8, -273.15, -459.67
Special: Infinity, -Infinity, NaN, 0.0, -0.0
Physical constants:
  Speed of light: 299792458 m/s = 2.998e8 m/s
  Planck constant: 6.62607015e-34 J⋅s
  Boltzmann constant: 1.380649e-23 J/K
  Avogadro number: 6.02214076e23 mol⁻¹
  Electron mass: 9.1093837015e-31 kg
  Elementary charge: 1.602176634e-19 C
  Gravitational constant: 6.67430e-11 m³⋅kg⁻¹⋅s⁻²""")

    # 日期和时间
    sections.append("""[Date formats]
ISO 8601: 2024-01-15, 2024-06-30, 2024-12-31, 2025-03-10
US format: 01/15/2024, 06/30/2024, 12/31/2024, 03/10/2025
EU format: 15/01/2024, 30/06/2024, 31/12/2024, 10/03/2025
Compact: 20240115, 20240630, 20241231, 20250310
Long form: January 15, 2024; June 30th, 2024; December 31st, 2024
Chinese: 2024年1月15日, 2024年6月30日, 2025年3月10日

[Time formats]
24-hour: 00:00:00, 09:15:30, 14:30:00, 23:59:59
12-hour: 12:00 AM, 9:15 AM, 2:30 PM, 11:59 PM
ISO 8601: 2024-01-15T09:30:00Z, 2024-06-30T14:30:00+08:00
Unix timestamp: 1704067200, 1719705600, 1735689600
Relative: 3 days ago, 2 weeks from now, last Monday, next Friday""")

    # 货币和金融
    sections.append("""[Currency and financial data]
USD: $0.01, $0.99, $1.00, $9.99, $42.50, $100.00, $999.99, $1,234.56
USD large: $10,000.00, $100,000.00, $1,000,000.00, $1,234,567,890.12
EUR: €0.99, €45.00, €1,234.56, €999,999.99
GBP: £9.99, £45.50, £999.99, £1,234,567.89
JPY: ¥100, ¥1,980, ¥12,800, ¥999,999, ¥1,234,567
CNY: ¥2,580, ¥12,800, ¥99,999, ¥1,234,567.89, 人民币 12,345.67 元
Other: ₹999, ₩15,000, ₿0.00234, CHF 1,234.56, CAD $99.99

Financial metrics:
Revenue: $4,567,890.12 | Growth: +23.4% YoY | Margin: 18.7%
Market cap: $2.87T | P/E ratio: 28.3x | EPS: $6.73
Dividend yield: 1.52% | Beta: 0.93 | 52-week range: $124.17 - $199.62
EBITDA: $890M | Debt/Equity: 0.45 | ROE: 156.7%
Quarterly revenue: Q1 $12.3B, Q2 $13.5B, Q3 $14.2B, Q4 $15.1B""")

    # 数学表达式
    sections.append("""[Mathematical expressions and formulas]
Algebra:
f(x) = 3x² + 2x - 7
g(x, y) = x²y - xy² + 2xy
h(t) = e^(-t/τ) × sin(2πft + φ)
Quadratic formula: x = (-b ± √(b² - 4ac)) / 2a

Calculus:
∫₀^∞ e^(-x²) dx = √π/2
d/dx [sin(x)] = cos(x)
∂f/∂x = 2xy + y²
∇²φ = ∂²φ/∂x² + ∂²φ/∂y² + ∂²φ/∂z²
lim(n→∞) (1 + 1/n)^n = e

Linear Algebra:
Matrix A = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
det(A) = ad - bc
Eigenvalue equation: Av = λv
||v|| = √(v₁² + v₂² + ... + vₙ²)
A⁻¹A = AA⁻¹ = I

Statistics:
μ = ∑(i=1 to n) xᵢ / n
σ² = ∑(i=1 to n) (xᵢ - μ)² / (n-1)
P(A|B) = P(B|A) × P(A) / P(B)
z = (x - μ) / σ
R² = 1 - SS_res / SS_tot

Complexity:
O(1), O(log n), O(n), O(n log n), O(n²), O(n³), O(2^n), O(n!)
Θ(n log n), Ω(n), o(n²)

Set theory and logic:
∀x ∈ ℝ: x² ≥ 0
∃n ∈ ℕ: n > 10⁹
A ∪ B, A ∩ B, A \\ B, A ⊂ B, A ⊆ B
¬(A ∧ B) ⟺ (¬A ∨ ¬B)  [De Morgan's law]

Famous identities:
Euler: e^(iπ) + 1 = 0
Pythagorean: a² + b² = c²
Fibonacci: F(n) = F(n-1) + F(n-2), F(0)=0, F(1)=1
Golden ratio: φ = (1 + √5) / 2 ≈ 1.6180339887...""")

    # 网络地址
    sections.append("""[Network addresses]
IPv4: 0.0.0.0, 127.0.0.1, 192.168.1.1, 10.0.0.1, 172.16.0.1, 255.255.255.0
IPv4 CIDR: 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16, 0.0.0.0/0
IPv6: ::1, ::, fe80::1, 2001:0db8:85a3:0000:0000:8a2e:0370:7334
IPv6 short: 2001:db8::1, fe80::1ff:fe23:4567:890a
Port numbers: :22, :80, :443, :3000, :5432, :6379, :8080, :8443, :27017
MAC address: 00:1A:2B:3C:4D:5E, FF:FF:FF:FF:FF:FF

Coordinates:
37.7749° N, 122.4194° W  (San Francisco)
31.2304° N, 121.4737° E  (Shanghai)
35.6762° N, 139.6503° E  (Tokyo)
51.5074° N, 0.1278° W   (London)
GPS: 37.422160, -122.084270  (Googleplex)""")

    result = "\n\n".join(sections)
    return save_category("cat4_numbers", result, TARGET_SIZES["cat4_numbers"])


# ═════════════════════════════════════════════════════════════════════
#  类别 5：专有名词 (10%)
# ═════════════════════════════════════════════════════════════════════
def collect_cat5_names():
    """从 Wikipedia 采集专有名词密集的文本"""
    log.info("🏢 采集类别5：专有名词...")

    # 使用预先准备的专有名词内容（离线模式）
    texts = []

    # 中文专有名词（百度百科等公开来源）
    chinese_names = """[中国科技公司与产品]
科大讯飞股份有限公司总部位于安徽省合肥市高新技术开发区。讯飞星火MAX-175B是其旗下大语言模型的代表作之一。科大讯飞在智能语音和自然语言处理领域拥有多项核心技术专利，其语音识别技术在国际评测中多次获得第一名。

阿里巴巴集团旗下的通义千问团队开发了Qwen3-235B-A22B，这是一个采用MoE架构的大语言模型，激活参数为22B。通义千问系列模型在多项中英文评测中表现优异。阿里云为通义千问提供了强大的算力支持。

智谱AI（Zhipu AI）成立于2019年，由清华大学计算机系技术成果转化而来。公司开发了GLM-4-Plus系列模型，CEO为张鹏。GLM系列使用SentencePiece分词器，与DeepSeek和Qwen的BPE分词器家族不同。

深度求索（DeepSeek）是杭州的一家人工智能公司，开发了DeepSeek-V3和DeepSeek-R1等大语言模型。DeepSeek-V3拥有671B参数，采用Mixture of Experts架构。该公司以开源策略著称，所有模型均在HuggingFace平台上公开发布。

百度公司推出了文心一言（ERNIE Bot），基于文心大模型4.0。百度创始人李彦宏表示公司将全面拥抱AI时代。百度在搜索引擎、自动驾驶（Apollo）和AI云服务领域均有布局。

腾讯推出了混元大模型，字节跳动推出了豆包（Doubao），商汤科技推出了日日新大模型。此外，月之暗面（Moonshot AI）的Kimi、零一万物的Yi系列、百川智能的Baichuan2也是中国AI领域的重要参与者。

华为昇腾（Ascend）系列AI芯片为国产大模型训练提供算力支持。盘古大模型是华为在AI领域的重要布局。华为海思半导体有限公司总部位于深圳市。

[中国高校与研究机构]
清华大学计算机科学与技术系、北京大学信息科学技术学院、中国科学院计算技术研究所、上海交通大学人工智能研究院、浙江大学计算机科学与技术学院、复旦大学自然语言处理实验室、南京大学人工智能学院、中国科学技术大学。

[国际AI研究机构]
Stanford HAI (Human-Centered AI Institute), MIT CSAIL, CMU LTI, UC Berkeley BAIR, Google Brain (now Google DeepMind), Meta FAIR (Fundamental AI Research), Microsoft Research, Allen Institute for AI (AI2), Mila (Quebec AI Institute), INRIA."""

    texts.append(chinese_names)
    
    # 产品名称密集文本
    product_names = """[AI Models and Products]
Large Language Models: GPT-4o, GPT-4o-mini, GPT-4-turbo, GPT-3.5-turbo, Claude-3.5-Sonnet, Claude-3-Opus, Claude-3-Haiku, Gemini-1.5-Pro, Gemini-1.5-Flash, Gemini-Ultra, LLaMA-3-70B, LLaMA-3-8B, Mistral-Large, Mistral-7B, Mixtral-8x22B, Command-R+, Yi-34B, Yi-6B, Baichuan2-13B, InternLM2-20B, Phi-3-medium, Qwen2.5-72B, DeepSeek-V3, DeepSeek-R1, GLM-4-Plus.

Image Generation: DALL-E 3, Midjourney v6, Stable Diffusion XL, Stable Diffusion 3, Flux.1, Adobe Firefly, Ideogram 2.0.

Developer Tools: GitHub Copilot, Cursor, Windsurf, Amazon CodeWhisperer, Tabnine, Replit AI.

Hardware: NVIDIA H100, NVIDIA A100, NVIDIA H200, NVIDIA B100 (Blackwell), AMD MI300X, Google TPU v5p, Intel Gaudi 2, Huawei Ascend 910B.

Frameworks: PyTorch 2.x, TensorFlow 2.x, JAX, Hugging Face Transformers, vLLM, TensorRT-LLM, DeepSpeed, Megatron-LM, ColossalAI."""

    texts.append(product_names)
    
    result = "\n\n".join(texts)
    return save_category("cat5_names", clean_text(result), TARGET_SIZES["cat5_names"])


# ═════════════════════════════════════════════════════════════════════
#  类别 6：缩写 / 特殊字符 (15%)
# ═════════════════════════════════════════════════════════════════════
def collect_cat6_special():
    """生成缩写、URL、JSON、Markdown 等特殊字符密集文本"""
    log.info("🔧 生成类别6：缩写/特殊字符...")
    
    sections = []
    
    sections.append("""[Technical Abbreviations in Context]
The LLM uses a BPE tokenizer trained on multilingual data. RLHF (Reinforcement Learning from Human Feedback) and DPO (Direct Preference Optimization) are common alignment techniques. RAG (Retrieval-Augmented Generation) combines retrieval with generation for improved factuality. CoT (Chain-of-Thought) prompting enables step-by-step reasoning. SFT (Supervised Fine-Tuning) precedes RLHF in the typical training pipeline. PPO (Proximal Policy Optimization) is the most common RL algorithm used in RLHF.

Modern NLP architectures include: Transformer (self-attention), MoE (Mixture of Experts), SSM (State Space Models like Mamba and Jamba), RNN variants (LSTM, GRU), KAN (Kolmogorov-Arnold Networks), and hybrid approaches combining CNN with attention mechanisms.

GPU computing: CUDA, cuDNN, NCCL, NVLink, TensorRT, ONNX Runtime, ROCm, HIP, oneAPI, OpenCL, Vulkan Compute, SYCL, Metal Performance Shaders (MPS).

ML metrics and benchmarks: F1-score, BLEU, ROUGE-L, METEOR, CIDEr, mAP@50, AUC-ROC, perplexity (PPL), bits-per-byte (BPB), MMLU, HumanEval, GSM8K, HellaSwag, ARC, TruthfulQA, MATH, BBH, IFEval.

Networking: TCP/IP, UDP, HTTP/2, HTTP/3, QUIC, gRPC, WebSocket, REST API, GraphQL, OAuth 2.0, JWT, TLS 1.3, SSH, SFTP, DNS, CDN, VPN, CIDR, NAT, DHCP, ARP.

Cloud services: AWS (EC2, S3, Lambda, SageMaker), GCP (GKE, BigQuery, Vertex AI), Azure (AKS, Blob Storage, OpenAI Service), OCI, IBM Cloud, Alibaba Cloud (ECS, PAI).""")

    sections.append("""[URLs and API Endpoints]
Repository URLs:
https://github.com/javirandor/anthropic-tokenizer
https://github.com/openai/tiktoken
https://github.com/google/sentencepiece
https://github.com/huggingface/tokenizers
https://huggingface.co/deepseek-ai/DeepSeek-V3
https://huggingface.co/Qwen/Qwen3-235B-A22B
https://huggingface.co/meta-llama/Meta-Llama-3-70B

API endpoints:
https://api.anthropic.com/v1/messages
https://api.openai.com/v1/chat/completions
https://api.openai.com/v1/embeddings
https://generativelanguage.googleapis.com/v1/models/gemini-pro:generateContent
http://localhost:8080/v1/tokenize?model=deepseek-v3&text=hello+world
https://spark-api.xf-yun.com/v3.5/chat
https://open.bigmodel.cn/api/paas/v4/chat/completions

Documentation:
https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview
https://platform.openai.com/docs/api-reference/chat/create
https://arxiv.org/abs/2401.06066
https://arxiv.org/abs/2307.09288
ftp://files.example.com/datasets/corpus_v2.tar.gz
ssh://git@github.com:anthropics/anthropic-sdk-python.git""")

    sections.append("""[JSON and Structured Data]
API Request:
{"model": "deepseek-v3", "messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Explain BPE tokenization."}], "temperature": 0.7, "max_tokens": 1024, "top_p": 0.95, "stream": true}

Tokenization Result:
{"text": "Security by obscurity does not work :)", "tokens": ["Security", " by", " obsc", "urity", " does", " not", " work", " :", ")"], "number_of_tokens": 9, "api_total_tokens_usage": 12, "tokenization_correct": true}

Model Config:
{"model_name": "DeepSeek-V3", "architecture": "MoE", "total_params": "671B", "active_params": "37B", "num_experts": 256, "experts_per_token": 8, "vocab_size": 128000, "context_length": 128000, "training_tokens": "14.8T", "tokenizer_type": "BPE"}

Nested Structure:
{"models": [{"name": "GPT-4", "params": "1.8T", "scores": {"mmlu": 86.4, "humaneval": 67.0, "gsm8k": 92.0}}, {"name": "Claude-3.5-Sonnet", "params": null, "scores": {"mmlu": 88.7, "humaneval": 92.0, "gsm8k": 96.4}}, {"name": "DeepSeek-V3", "params": "671B", "scores": {"mmlu": 87.1, "humaneval": 65.2, "gsm8k": 91.6}}], "last_updated": "2024-12-01T00:00:00Z"}

Array types:
[1, 2, 3, 4, 5]
["hello", "world", null, true, false]
[{"id": 1, "type": "text"}, {"id": 2, "type": "code"}, {"id": 3, "type": null}]
[]
{}""")

    sections.append("""[File Paths and Environment Variables]
Unix paths:
/home/user/.config/tokenizer/settings.json
/usr/local/lib/python3.11/site-packages/transformers/models/auto/tokenization_auto.py
/opt/ml/model/tokenizer.json
/var/log/tokenizer/access.log
/tmp/anthropic-tokenizer/output/corpus_tokenized.jsonl
~/projects/anthropic-tokenizer/src/consolidate_vocab.py
../data/raw_corpus.txt
./corpus/corpus.jsonl

Windows paths:
C:\\Users\\Documents\\Projects\\tokenizer-analysis\\raw_corpus.txt
C:\\Program Files\\Python311\\Lib\\site-packages\\transformers\\
D:\\datasets\\wikipedia\\en\\articles.jsonl
%APPDATA%\\tokenizer\\config.yaml
%USERPROFILE%\\.huggingface\\token

Environment variables:
CUDA_VISIBLE_DEVICES=0,1,2,3
PYTHONPATH=/opt/ml/code:/home/user/lib
ANTHROPIC_API_KEY=sk-ant-api03-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
MODEL_NAME=deepseek-ai/DeepSeek-V3
BATCH_SIZE=32 NUM_EPOCHS=3 LEARNING_RATE=2e-5
TOKENIZERS_PARALLELISM=false
TRANSFORMERS_CACHE=/data/.cache/huggingface
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8""")

    sections.append("""[Markdown and Rich Text Formatting]
# Main Heading
## Sub-heading with **bold** and *italic*
### Third level: `inline code` and ~~strikethrough~~

**Bold text**, *italic text*, ***bold italic***, ~~strikethrough~~, `inline code`
[Link text](https://example.com "Optional title")
![Alt text for image](https://example.com/image.png)

> Blockquote with **formatting**
> > Nested blockquote
> Multiple lines in blockquote

Ordered list:
1. First item
2. Second item
   1. Nested item 2a
   2. Nested item 2b
3. Third item

Unordered list:
- Item with `code`
- Item with [link](url)
  - Nested item
  * Alternative bullet
  + Another alternative

Task list:
- [ ] Unchecked task: Build corpus
- [x] Checked task: Install dependencies
- [ ] Pending: Run analysis

Table:
| Model | Params | Vocab | Context |
|:------|-------:|:-----:|---------|
| GPT-4 | ~1.8T | 100K | 128K |
| DeepSeek-V3 | 671B | 128K | 128K |
| Qwen3-235B | 235B | 150K+ | 32K |

Code blocks:
```python
def tokenize(text: str) -> list[str]:
    return bpe_tokenizer.encode(text)
```

```json
{"key": "value", "number": 42}
```

Footnotes:
This is a statement[^1] with multiple references[^2].
[^1]: First footnote content.
[^2]: Second footnote content.

Math (LaTeX):
$E = mc^2$
$$\\sum_{i=1}^{n} x_i = x_1 + x_2 + \\cdots + x_n$$

Horizontal rules:
---
***
___""")

    sections.append("""[XML, HTML, and Config Files]
HTML:
<div class="container" id="main-content" data-page="analysis">
  <header role="banner">
    <h1>Tokenizer Analysis Dashboard</h1>
    <nav aria-label="main navigation">
      <a href="/models" class="active">Models</a>
      <a href="/comparison">Comparison</a>
    </nav>
  </header>
  <main>
    <section class="model-card" data-model-id="deepseek-v3">
      <h2>DeepSeek-V3 <span class="badge">Open Source</span></h2>
      <p>Parameters: <strong>671B</strong> | Vocab: <code>128,000</code></p>
      <pre><code class="language-python">tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V3")</code></pre>
    </section>
  </main>
  <footer>&copy; 2024 Tokenizer Research Project</footer>
</div>

XML Config:
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
  <models>
    <model name="deepseek-v3" type="open-source" vocab-size="128000">
      <tokenizer family="BPE" source="huggingface"/>
      <path>deepseek-ai/DeepSeek-V3</path>
    </model>
    <model name="spark-max" type="closed-source" vocab-size="unknown">
      <tokenizer family="unknown" source="api-probe"/>
      <api endpoint="https://spark-api.xf-yun.com/v3.5/chat"/>
    </model>
  </models>
</configuration>

YAML Config:
# tokenizer_config.yaml
project:
  name: "tokenizer-comparison"
  version: "2.0"
models:
  - name: "DeepSeek-V3"
    path_type: A
    hf_repo: "deepseek-ai/DeepSeek-V3"
  - name: "Spark-MAX-175B"
    path_type: B
    api_endpoint: "https://spark-api.xf-yun.com"
corpus:
  min_size_kb: 200
  max_size_kb: 400
  chunk_size: 400""")

    sections.append("""[Special Symbols and Operators]
Comparison: == != >= <= > < <> !== === ~= =~
Assignment: = += -= *= /= //= **= %= &= |= ^= <<= >>= ??= &&= ||=
Arithmetic: + - * / // ** % @ (matrix multiply)
Logical: && || ! and or not xor nand nor
Bitwise: & | ^ ~ << >> >>>
Arrow and lambda: -> => <- --> <-- <-> :: ... .. ..<
Scope/access: :: . -> => ?. ?? ?:
Pipe and compose: | |> >> << >>= <|
Regex metacharacters: . * + ? ^ $ [] {} () | \\ \\d \\w \\s \\b
Escape sequences: \\n \\t \\r \\\\ \\' \\" \\0 \\x1b[31m \\u0041 \\U0001F600
String delimiters: "double" 'single' `backtick` \"\"\"triple\"\"\" '''triple'''
Comment markers: // /* */ # -- <!-- --> ''' \"\"\" ;; %% (* *)""")

    result = "\n\n".join(sections)
    return save_category("cat6_special", result, TARGET_SIZES["cat6_special"])


# ═════════════════════════════════════════════════════════════════════
#  类别 7：中文文本 (10%)
# ═════════════════════════════════════════════════════════════════════
def collect_cat7_chinese():
    """从中文 Wikipedia 和手写素材采集中文文本"""
    log.info("🇨🇳 采集类别7：中文文本...")

    # 使用预先准备的中文文本内容（离线模式）
    texts = []

    # ── 手写中文素材（确保各种风格覆盖）──
    handwritten_chinese = """[技术文档风格]
深度学习模型的词表对比分析是自然语言处理领域的一个重要研究方向。通过比较不同模型的Tokenizer分词结果，可以揭示其训练数据的偏重差异。本项目采用Jaccard相似度、余弦相似度和加权重叠度三种指标进行量化分析。

模型训练过程中，词表的构建通常采用字节对编码（Byte Pair Encoding, BPE）算法。该算法从基本字符集出发，通过迭代合并最高频的相邻字符对来扩展词表。不同的训练语料和合并次数会导致截然不同的词表结构。这种差异是我们进行跨模型对比的基础。

向量数据库（Vector Database）是检索增强生成（RAG）系统的核心组件。常见的开源方案包括Milvus、Weaviate、Qdrant和Chroma。选择合适的向量数据库需要考虑数据规模、查询延迟、索引类型（HNSW、IVF、PQ）等因素。在大规模部署场景下，分布式架构和数据一致性也是重要的考量维度。

[科普文章风格]
你有没有想过，当你在ChatGPT或者文心一言中输入一句话时，AI是怎么"理解"你的文字的？其实，AI并不能直接读取汉字或英文单词。它需要先把文字切分成一个个小片段，这些片段就叫做Token。

比如"人工智能"这个词，在DeepSeek的词表中可能被切分为"人工"和"智能"两个Token；而在某些国际模型中，可能被切分为"人"、"工"、"智"、"能"四个单字Token。这种差异看似微小，实际上反映了模型训练时使用的中文语料的多少。中文语料越多，模型就越倾向于把常见的中文词组作为整体保留在词表中。

为什么不同的大模型用不同的词表呢？这就好比不同的人有不同的词汇量。一个以中文为母语的人，可能把"量子纠缠"当作一个整体来理解；而一个刚学中文的外国人，可能需要把它拆成四个字来认识。

[新闻报道风格]
据新华社北京3月10日电，我国科研团队在人工智能领域取得重大突破。由中国科学院计算技术研究所和北京大学联合开展的研究项目，成功开发出新一代大语言模型评测框架。该框架能够全面评估模型在理解、推理、生成等多个维度的能力。

国家发展和改革委员会近日发布《关于促进人工智能产业高质量发展的指导意见》。意见指出，要加强基础研究投入，推动大模型技术创新，培育新质生产力。同时，要注重人工智能安全治理和伦理规范建设，确保AI技术发展惠及全体人民。

工业和信息化部数据显示，2024年我国人工智能核心产业规模超过6500亿元，同比增长约25%。全国已有超过200个人工智能大模型完成备案，涵盖通用大模型和行业大模型两大类别。

[古文与成语]
学而时习之，不亦说乎？有朋自远方来，不亦乐乎？人不知而不愠，不亦君子乎？
知之为知之，不知为不知，是知也。温故而知新，可以为师矣。
三人行，必有我师焉。择其善者而从之，其不善者而改之。
学而不思则罔，思而不学则殆。

常用成语集锦：
举一反三、融会贯通、循序渐进、持之以恒、触类旁通、厚积薄发
画蛇添足、杯弓蛇影、亡羊补牢、刻舟求剑、守株待兔、掩耳盗铃
运筹帷幄、胸有成竹、博学多才、学富五车、才高八斗、出类拔萃
千里之行始于足下、不积跬步无以至千里、工欲善其事必先利其器

唐诗宋词选摘：
床前明月光，疑是地上霜。举头望明月，低头思故乡。
春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。
白日依山尽，黄河入海流。欲穷千里目，更上一层楼。
大江东去，浪淘尽，千古风流人物。

[社交媒体/口语风格]
今天天气超好，出去走走吧！感觉这家店的奶茶很不错 👍
刚看了DeepSeek-V3的论文，671B参数量太猛了吧，而且还是开源的！
有没有人试过用anthropic-tokenizer来分析其他模型的词表？求分享经验~
大家觉得Qwen3和DeepSeek-V3哪个中文能力更强？评测结果好像各有优劣
这个bug搞了一下午都没修好，太难了😭 明天继续肝吧
周末去看了《流浪地球3》，特效真的太震撼了，推荐！
今天加班到10点，外卖都凉了... 不过项目终于上线了 🎉

[正式公文风格]
关于开展2024年度人工智能技术标准化工作的通知

各有关单位：
为贯彻落实《新一代人工智能发展规划》精神，加强人工智能领域标准化建设，现将有关事项通知如下：
一、工作目标
围绕大模型技术、数据安全、算法评估等重点领域，制定一批急需的国家标准和行业标准。
二、重点任务
（一）完善大模型评测标准体系
（二）建立数据标注质量规范
（三）制定模型安全评估指南
（四）推动算法透明度标准研制
三、进度安排
第一阶段（1-3月）：完成标准需求调研和立项论证
第二阶段（4-9月）：组织标准起草和征求意见
第三阶段（10-12月）：完成标准审查和报批"""

    texts.append(handwritten_chinese)
    
    result = "\n\n".join(texts)
    return save_category("cat7_chinese", clean_text(result), TARGET_SIZES["cat7_chinese"])


# ═════════════════════════════════════════════════════════════════════
#  类别 8：混合 / 边界情况 (5%)
# ═════════════════════════════════════════════════════════════════════
def collect_cat8_mixed():
    """生成边界情况和混合格式文本"""
    log.info("🌈 生成类别8：混合/边界情况...")
    
    content = """[中英混杂 - Code Switching]
今天的meeting讨论了LLM的tokenization问题，主要focus在BPE和SentencePiece的区别 🤔
这个model的performance真的很不错，accuracy达到了SOTA水平，比baseline高了3个点
我们team用了3个A100 GPU training了大概48个hours，loss收敛得很快
下周的deadline是submit paper到ACL 2025，还需要finalize一下experiment section
请帮我review一下这个PR，主要是refactor了tokenizer module的代码结构
刚onboard的新同事很nice，他之前在Google做过similar的project
老板说这个feature要ASAP上线，但是QA那边还没sign off
今天的standup提到了一个critical bug，影响了production环境的inference latency
这个API的rate limit太低了，需要implement一个retry mechanism with exponential backoff
我们的CI/CD pipeline又挂了，看起来是docker image的dependency问题

[Emoji Comprehensive Test]
Basic faces: 😀 😃 😄 😁 😆 😅 🤣 😂 🙂 🙃 😉 😊 😇 🥰 😍 🤩 😘 😗
Thinking: 🤔 🤨 😐 😑 😶 🫥 😏 😒 🙄 😬 🤥 😌 😔 🤤 😴
Gestures: 👋 🤚 🖐️ ✋ 🖖 👌 🤌 🤏 ✌️ 🤞 🤟 🤘 🤙 👈 👉 👆 🖕 👇 ☝️ 👍 👎 ✊ 👊 🤛 🤜 👏 🙌 🫶 👐 🤲 🤝 🙏
ZWJ Sequences: 👨‍💻 👩‍🔬 👨‍🎨 👩‍⚕️ 👨‍🍳 👩‍🎓 👨‍✈️ 👩‍🚀 🧑‍💼 👨‍👩‍👧‍👦
Skin tones: 👋🏻 👋🏼 👋🏽 👋🏾 👋🏿 👍🏻 👍🏼 👍🏽 👍🏾 👍🏿
Flags: 🇨🇳 🇺🇸 🇬🇧 🇯🇵 🇰🇷 🇩🇪 🇫🇷 🇮🇳 🇧🇷 🇷🇺 🇦🇺 🇨🇦 🇸🇬 🇮🇱 🇺🇦
Flag sequences: 🏳️ 🏴 🏁 🏳️‍🌈 🏳️‍⚧️ 🏴‍☠️
Objects: 💻 📱 ⌨️ 🖥️ 🖨️ 💾 💿 📀 🔬 🔭 📡 🛰️ 🚀 ✈️ 🏠 🏢

[Unicode Special Characters]
Em dash: — En dash: – Ellipsis: … Smart quotes: "hello" 'world' «guillemets»
Fractions: ½ ¼ ¾ ⅓ ⅔ ⅕ ⅖ ⅗ ⅘ ⅙ ⅚ ⅛ ⅜ ⅝ ⅞
Superscripts: ⁰ ¹ ² ³ ⁴ ⁵ ⁶ ⁷ ⁸ ⁹ ⁿ ⁱ
Subscripts: ₀ ₁ ₂ ₃ ₄ ₅ ₆ ₇ ₈ ₉
Symbols: © ® ™ § ¶ † ‡ • ‣ ◦ ° ± × ÷ ≈ ≠ ≤ ≥ ∞ √ ∑ ∏ ∫ ∂ ∆ ∇ ∈ ∉ ∋ ⊂ ⊃ ⊆ ⊇ ∪ ∩
Currency: $ € £ ¥ ₹ ₿ ₩ ₽ ₫ ₺ ₴ ₸ ₦ ₡ ₲ 元
Arrows: → ← ↑ ↓ ↔ ↕ ⇒ ⇐ ⇑ ⇓ ⇔ ⇕ ↗ ↘ ↙ ↖ ↩ ↪ ⤴ ⤵
Box drawing: ┌─┬─┐ │ │ │ ├─┼─┤ │ │ │ └─┴─┘ ╔═╦═╗ ║ ║ ║ ╠═╬═╣ ║ ║ ║ ╚═╩═╝
Greek: α β γ δ ε ζ η θ ι κ λ μ ν ξ ο π ρ σ τ υ φ χ ψ ω Γ Δ Θ Λ Ξ Π Σ Φ Ψ Ω
Cyrillic: А Б В Г Д Е Ж З И К Л М Н О П Р С Т У Ф Х Ц Ч Ш Щ Ъ Ы Ь Э Ю Я

[Accented and Non-ASCII Latin]
Café naïve résumé über façade piñata jalapeño señor mañana
Ångström naïveté protégé vis-à-vis tête-à-tête
São Paulo, Zürich, München, Malmö, Łódź, Kraków, Gdańsk
Dvořák, Brønsted, Ørsted, Gödel, Möbius, Müller, Böhm
Crème brûlée, entrée, fiancée, soirée, pièce de résistance

[Multilingual Greetings]
English: Hello, how are you today? Nice to meet you!
French: Bonjour, comment allez-vous aujourd'hui? Enchanté!
Spanish: ¡Hola! ¿Cómo estás hoy? ¡Mucho gusto!
German: Hallo, wie geht es Ihnen heute? Freut mich!
Italian: Ciao, come stai oggi? Piacere di conoscerti!
Portuguese: Olá, como você está hoje? Prazer em conhecê-lo!
Japanese: こんにちは、今日はお元気ですか？はじめまして！
Korean: 안녕하세요, 오늘 기분이 어떠세요? 만나서 반갑습니다!
Russian: Привет, как у вас дела сегодня? Приятно познакомиться!
Arabic: مرحبا، كيف حالك اليوم؟ تشرفت بمعرفتك!
Hindi: नमस्ते, आज आप कैसे हैं? आपसे मिलकर खुशी हुई!
Thai: สวัสดีครับ วันนี้เป็นอย่างไรบ้าง? ยินดีที่ได้รู้จัก!
Vietnamese: Xin chào, hôm nay bạn có khỏe không? Rất vui được gặp bạn!
Turkish: Merhaba, bugün nasılsınız? Tanıştığımıza memnun oldum!
Hebrew: !שלום, מה שלומך היום? נעים להכיר

[Repetition and Pattern Tests]
Single char: aaaaaaaaaa bbbbbbbbbb cccccccccc dddddddddd
Pairs: ababababab cdcdcdcdcd efefefef ghghghgh
Triples: abcabcabcabc xyzxyzxyzxyz 123123123123
Words: hello hello hello hello world world world world
Increasing: a aa aaa aaaa aaaaa aaaaaa aaaaaaa
Decreasing: zzzzzzz zzzzzz zzzzz zzzz zzz zz z
Alternating case: aAbBcCdD AaBbCcDd hElLo WoRlD
Punctuation runs: ....... !!!!!!!! ???????? ~~~~~~~~ ------
Mixed runs: a1b2c3d4e5 1a2b3c4d5e z9y8x7w6v5

[Complex Mixed Content]
The server at 192.168.1.100:8080 handled 1,234,567 requests in 3.5 hours, achieving 99.97% uptime with a p99 latency of 23ms. Total data transferred: 1.2TB across 45,678 unique sessions from IPs including 10.0.0.0/8 and 172.16.0.0/12 subnets. Error rate dropped from 0.03% to 0.001% after the v2.1.3-beta.4 hotfix deployed at 2024-03-15T14:30:00Z.

训练配置: model=DeepSeek-V3, batch_size=32, lr=2e-5, warmup_steps=1000, total_steps=100000, fp16=True, gradient_accumulation_steps=8, max_grad_norm=1.0, weight_decay=0.01

Changelog v3.2.1 (2024-12-15):
- Fixed: tokenizer.encode() 在处理包含\\x00字节的UTF-8文本时crash (#1234)
- Added: 支持GLM-4-Plus的SentencePiece分词器 (PR #1256)
- Changed: 默认chunk_size从256调整为400字符
- Deprecated: Python 3.8 support will be removed in v4.0
- Security: Updated dependency requests>=2.31.0 (CVE-2024-XXXXX)

[Edge case: very long compound words]
Supercalifragilisticexpialidocious
Pneumonoultramicroscopicsilicovolcanoconiosis
Donaudampfschifffahrtsgesellschaftskapitän
Rechtsschutzversicherungsgesellschaften
Incomprehensibilities
Antidisestablishmentarianism
Honorificabilitudinitatibus
Floccinaucinihilipilification
电气化铁道牵引变电所变压器油中溶解气体分析
中华人民共和国国家发展和改革委员会
"""
    
    return save_category("cat8_mixed", content.strip(), TARGET_SIZES["cat8_mixed"])


# ═════════════════════════════════════════════════════════════════════
#  合并 & 质量检查 & JSONL 转换
# ═════════════════════════════════════════════════════════════════════
def merge_corpus():
    """合并所有类别文件为 raw_corpus.txt"""
    log.info("📦 合并所有类别...")
    
    categories = [
        ("cat1_english",   "Common English Text"),
        ("cat2_technical", "Technical / Scientific Text"),
        ("cat3_code",      "Code Snippets"),
        ("cat4_numbers",   "Numbers and Mathematics"),
        ("cat5_names",     "Proper Nouns"),
        ("cat6_special",   "Abbreviations / Special Characters"),
        ("cat7_chinese",   "Chinese Text"),
        ("cat8_mixed",     "Mixed / Edge Cases"),
    ]
    
    parts = []
    for filename, label in categories:
        filepath = CATEGORY_DIR / f"{filename}.txt"
        if filepath.exists():
            content = filepath.read_text(encoding="utf-8")
            parts.append(f"=== CATEGORY: {label} ===\n\n{content}")
        else:
            log.warning(f"  ⚠ 缺失: {filename}")
    
    merged = "\n\n\n".join(parts)
    
    # 清理：移除 BOM，统一换行
    if merged.startswith("\ufeff"):
        merged = merged[1:]
    merged = merged.replace("\r\n", "\n")
    merged = re.sub(r"\n{4,}", "\n\n\n", merged)
    
    RAW_CORPUS.write_text(merged, encoding="utf-8")
    size = RAW_CORPUS.stat().st_size
    log.info(f"  ✓ raw_corpus.txt: {size/1024:.1f} KB")
    return size


def quality_check():
    """质量检查"""
    log.info("🔍 质量检查...")
    
    content = RAW_CORPUS.read_text(encoding="utf-8")
    total_bytes = len(content.encode("utf-8"))
    
    # 1. 总规模
    log.info(f"  总规模: {total_bytes/1024:.1f} KB")
    if total_bytes < TARGET_TOTAL_MIN:
        log.warning(f"  ⚠ 规模不足！最低要求 {TARGET_TOTAL_MIN/1024:.0f} KB")
    elif total_bytes > TARGET_TOTAL_MAX:
        log.warning(f"  ⚠ 规模超标！最大限制 {TARGET_TOTAL_MAX/1024:.0f} KB")
    else:
        log.info(f"  ✓ 规模合格 ({TARGET_TOTAL_MIN/1024:.0f}-{TARGET_TOTAL_MAX/1024:.0f} KB)")
    
    # 2. 类别覆盖和占比
    categories = content.split("=== CATEGORY:")
    log.info(f"  类别数量: {len(categories) - 1}")
    
    for cat in categories[1:]:
        name = cat.split("===")[0].strip()
        cat_bytes = len(cat.encode("utf-8"))
        pct = cat_bytes / total_bytes * 100
        log.info(f"    {name}: {cat_bytes/1024:.1f} KB ({pct:.1f}%)")
    
    # 3. 编码检查
    try:
        content.encode("utf-8")
        log.info("  ✓ UTF-8 编码正常")
    except UnicodeEncodeError as e:
        log.warning(f"  ⚠ 编码问题: {e}")
    
    # 4. 检查是否有 BOM
    raw_bytes = RAW_CORPUS.read_bytes()
    if raw_bytes[:3] == b"\xef\xbb\xbf":
        log.warning("  ⚠ 文件包含 BOM 头")
    else:
        log.info("  ✓ 无 BOM 头")
    
    # 5. 检查行尾
    if b"\r\n" in raw_bytes:
        log.warning("  ⚠ 包含 CRLF 行尾")
    else:
        log.info("  ✓ 统一 LF 行尾")
    
    # 6. 语言检查
    has_chinese = bool(re.search(r"[\u4e00-\u9fff]", content))
    has_english = bool(re.search(r"[a-zA-Z]{3,}", content))
    has_code = bool(re.search(r"(def |function |class |import |#include)", content))
    has_numbers = bool(re.search(r"\d{6,}", content))
    has_emoji = bool(re.search(r"[\U0001F600-\U0001F64F]", content))
    
    log.info(f"  包含中文: {'✓' if has_chinese else '✗'}")
    log.info(f"  包含英文: {'✓' if has_english else '✗'}")
    log.info(f"  包含代码: {'✓' if has_code else '✗'}")
    log.info(f"  包含大数字: {'✓' if has_numbers else '✗'}")
    log.info(f"  包含Emoji: {'✓' if has_emoji else '✗'}")
    
    return total_bytes


def convert_to_jsonl():
    """将 raw_corpus.txt 转换为 corpus.jsonl"""
    log.info("📄 转换为 JSONL...")
    
    content = RAW_CORPUS.read_text(encoding="utf-8")
    
    # 移除类别标记
    content = re.sub(r"=== CATEGORY:.*?===\n*", "", content)
    
    # 按段落分块，控制块大小
    CHUNK_SIZE = 400  # 字符数
    chunks = []
    current = ""
    
    for para in content.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        
        if len(current) + len(para) > CHUNK_SIZE and current:
            chunks.append(current.strip())
            current = para
        else:
            current += ("\n" + para) if current else para
    
    if current.strip():
        chunks.append(current.strip())
    
    # 过滤过短的块
    chunks = [c for c in chunks if len(c) >= 30]
    
    # 写入 JSONL
    with open(JSONL_FILE, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps({"text": chunk}, ensure_ascii=False) + "\n")
    
    total_chars = sum(len(c) for c in chunks)
    avg_size = total_chars / len(chunks) if chunks else 0
    
    log.info(f"  ✓ 生成 {len(chunks)} 个 chunks")
    log.info(f"  ✓ 平均块大小: {avg_size:.0f} 字符")
    log.info(f"  ✓ 保存至: {JSONL_FILE}")


# ═════════════════════════════════════════════════════════════════════
#  主入口
# ═════════════════════════════════════════════════════════════════════
def main():
    print("""
╔══════════════════════════════════════════════════════════════╗
║     Tokenizer 词表对比项目 - raw_corpus.txt 自动构建器       ║
║     目标: 200-400 KB, 8 大类别, UTF-8 编码                   ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    # 创建目录
    OUTPUT_DIR.mkdir(exist_ok=True)
    CATEGORY_DIR.mkdir(exist_ok=True)
    
    # 按类别采集
    sizes = {}
    collectors = [
        ("cat1_english",   collect_cat1_english),
        ("cat2_technical", collect_cat2_technical),
        ("cat3_code",      collect_cat3_code),
        ("cat4_numbers",   collect_cat4_numbers),
        ("cat5_names",     collect_cat5_names),
        ("cat6_special",   collect_cat6_special),
        ("cat7_chinese",   collect_cat7_chinese),
        ("cat8_mixed",     collect_cat8_mixed),
    ]
    
    for name, collector in collectors:
        try:
            sizes[name] = collector()
        except Exception as e:
            log.error(f"  ✗ {name} 采集失败: {e}")
            import traceback
            traceback.print_exc()
            sizes[name] = 0
    
    print()
    
    # 合并
    total_size = merge_corpus()
    
    print()
    
    # 质量检查
    quality_check()
    
    print()
    
    # 转换 JSONL
    convert_to_jsonl()
    
    # 最终汇总
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║  ✅ 构建完成！                                               ║
║                                                              ║
║  输出文件:                                                   ║
║    📄 {str(RAW_CORPUS):<52s} ║
║    📄 {str(JSONL_FILE):<52s} ║
║                                                              ║
║  总规模: {total_size/1024:.1f} KB                                          ║
║                                                              ║
║  下一步:                                                     ║
║    1. 检查 raw_corpus.txt 内容质量                           ║
║    2. 用 corpus.jsonl 进行路径A/B的Token提取                 ║
╚══════════════════════════════════════════════════════════════╝
    """)


if __name__ == "__main__":
    main()
