# Prompt Efficiency Analyzer

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Alpha-yellow.svg)]()

</div>

一种通过"输出效率成本"来衡量提示词质量的 CLI 工具 - 自动生成多个提示词变体，并分析哪些提示词能以最小的 token 成本获得高质量输出。

## 简介

在大语言模型（LLM）应用开发中，提示词工程（Prompt Engineering）对输出质量有决定性影响。然而，高质量往往伴随着高 token 成本。`Prompt Efficiency Analyzer` 帮助你找到**质量与效率的平衡点**：

- **自动生成提示词变体**：通过同义词替换、结构变化、角色切换、风格调整等方法生成多样化提示词
- **多维度质量评估**：使用 LLM 作为裁判评估提示词的相关性、完整性、连贯性、事实性、简洁性和创造力
- **效率评分系统**：结合质量分数与 token/成本指标，计算效率得分
- **模式提取**：从高效提示词中提取可复用的模式和最佳实践

## 安装

```bash
cd prompt-efficiency-analyzer
python -m pip install -e .
```

或手动安装：

```bash
pip install -r requirements.txt
```

## 使用前配置

1. 复制 `.env.example` 并重命名为 `.env`：

```bash
cp .env.example .env
```

2. 编辑 `.env` 填写你的 API 密钥：

```env
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

## 常用示例

### 示例 1：快速评估提示词效率

使用预设配置快速评估提示词：

```bash
python main.py analyze \
    --prompt "用简单语言解释黑洞" \
    --task "科学科普解释" \
    --config quick
```

### 示例 2：深入分析提示词

使用详细配置进行完整分析：

```bash
python main.py analyze \
    --prompt "编写一个社交媒体爬虫" \
    --task "Python 网络爬虫教程" \
    --variants 10 \
    --model gpt-4 \
    --output text
```

### 示例 3： 查看所有高效提示模式

生成多个变体后，系统会自动提取高效提示的模式：

```bash
python main.py analyze \
    --prompt "如何学习机器学习" \
    --task "学习路径规划" \
    --variants 15 \
    --output text
```

报告末尾会显示：
- **PATTERNS FROM EFFICIENT PROMPTS**：高效提示的共同特征
- **Recommendations**：改进建议

### 示例 4：批量生成提示词变体

不调用 LLM，仅生成变体列表：

```bash
python main.py generate \
    --prompt "编写单元测试" \
    --count 20 \
    --method all
```

### 示例 5：创建自定义提示配置

创建并保存自定义预设：

```bash
# 创建自定义预设
python main.py preset create my-preset \
    --variants 8 \
    --methods synonym,structure,role \
    --temperature 0.8 \
    --use-llm

# 查看所有预设
python main.py preset list

# 使用自定义预设
python main.py analyze \
    --prompt "你的提示" \
    --task "你的任务" \
    --config my-preset
```

### 示例 6：JSON 格式输出

用于程序化处理：

```bash
python main.py analyze \
    --prompt "API 设计最佳实践" \
    --task "技术文档" \
    --output json > results.json

# 查看结果
cat results.json
```

## 基本用法

### 分析提示词效率

```bash
python main.py analyze \
    --prompt "解释量子计算" \
    --task "教育性解释" \
    --variants 5 \
    --output json
```

### 生成提示词变体

```bash
python main.py generate \
    --prompt "编写一个 Python 函数" \
    --count 5 \
    --method all
```

### 查看帮助

```bash
python main.py --help
```

## 命令参考

### `analyze`

分析提示词效率的完整流程：

```bash
python main.py analyze [OPTIONS]
```

| 选项 | 说明 | 默认值 |
|------|------|--------|
| `--prompt, -p` | 要分析的基线提示词（必需） | - |
| `--task, -t` | 任务描述（必需） | - |
| `--variants, -v` | 生成的变体数量 | 5 |
| `--model, -m` | 使用的模型（可选） | 默认模型 |
| `--output, -o` | 输出格式：text 或 json | text |

### `generate`

生成提示词变体：

```bash
python main.py generate [OPTIONS]
```

| 选项 | 说明 | 默认值 |
|------|------|--------|
| `--prompt, -p` | 基线提示词（必需） | - |
| `--count, -c` | 变体数量 | 5 |
| `--method` | 变化方法：all, synonym, structure, role, style | all |

## 变化方法

- **synonym**：同义词替换
- **structure**：结构变化（直接、分步、苏格拉底式）
- **role**：角色变化（专家、教师、朋友、批评者、助手）
- **style**：风格变化（正式/非正式、简洁/详细）
- **all**：组合所有方法

## 项目结构

```
prompt-efficiency-analyzer/
├── main.py                 # CLI 入口
├── requirements.txt        # 依赖包
├── .env.example           # 环境变量示例
├── .gitignore             # Git 忽略配置
├── prompts/               # 提示词模块
│   ├── __init__.py
│   └── generator.py       # 变体生成器
├── evaluation/            # 评估模块
│   ├── __init__.py
│   └── metrics/           # 质量指标
│       ├── __init__.py
│       └── ...
├── utils/                 # 工具模块
│   ├── __init__.py
│   └── api_client.py      # LLM API 客户端
├── tests/                 # 测试文件
│   ├── __init__.py
│   └── ...
└── README.md
```

## 测试

```bash
python -m pytest tests/ -v
```

## 贡献

欢迎提交 Issue 和 Pull Request！

## 许可证

MIT License - 详见 [LICENSE](LICENSE)

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
