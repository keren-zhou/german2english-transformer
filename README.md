# 德英翻译 Transformer

基于 PyTorch 实现的 Transformer 德语→英语翻译模型。

## 快速开始

```bash
# 训练模型
python train_update.py 

# 测试翻译
python evaluation.py

```

## 数据集

使用 [Multi30k](https://github.com/multi30k/dataset) 德英平行语料库：
- 训练集：29,000 句对
- 验证集：1,014 句对

## 翻译效果

```
德语: Zwei junge weiße Männer sind im Freien in der Nähe vieler Büsche.
英语: Two young, White males are outside near many bushes.

德语: Ein Mann in einem blauen Hemd steht auf einer Leiter und putzt ein Fenster.
英语: A man in a blue shirt is standing on a ladder cleaning a window.
```

## 项目结构

```
translator-transformer/
├── train_update.py     # 训练脚本（主要使用）
├── train.py            # 训练脚本（简要训练学习流程）
├── evaluation.py       # 翻译测试
├── transformer.py      # Transformer 模型
├── encoder.py          # 编码器
├── decoder.py          # 解码器
├── encoder_block.py    # 编码器层
├── decoder_block.py    # 解码器层
├── multihead_attn.py   # 多头注意力
├── emb.py              # 位置编码词嵌入
├── dataset.py          # 数据加载与预处理
├── config.py           # 全局配置
└── data/               # 训练数据
    ├── train.de/en
    └── val.de/en
```

## 核心原理

### 缩放点积注意力

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

### 详细说明

1. 对数据集进行预处理，包括分词、构建词汇表。就是把token-索引，包括 unk, pad, bos, eos 等特殊符号加入词表。
2. 带位置信息的词嵌入，将token的索引转换为词向量，并添加位置信息。
3. q k要一样宽，v不一定，输入的是emb_size，输出v_size，atten_mask矩阵是将pad给打一个最小的分
4. 多头注意力，各个头关注不同的方面
5. encoder block：输入-多头注意力-残差-层归一化-前馈网络-残差-层归一化-输出。 
6. 堆叠多个encoder block形成encoder。
7. decoder block：输入-掩码多头注意力-残差-层归一化-交叉多头注意力-残差-层归一化-前馈网络-残差-层归一化-输出。
8. 掩码注意力：即要屏蔽pad位置，还要屏蔽未来位置。
9. 堆叠多个decoder block形成decoder。
10. liner层+softmax：将decoder的输出映射到词汇表大小的维度，得到每个词的预测概率分布。
11. transformer：encoder-decoder结构，输入源语言句子，输出目标语言句子。
12. 训练过程：使用交叉熵损失函数和Adam优化器进行训练。
13. 评估过程：使用BLEU评分评估翻译质量。

### Transformer 架构

<p align="center">
  <img src="image.png" width="30%" />
</p>

- **Encoder**: 多头自注意力 → Add & Norm → 前馈网络 → Add & Norm
- **Decoder**: 掩码自注意力 → 交叉注意力 → 前馈网络（每层都有残差连接和层归一化）
- **掩码机制**: 屏蔽 PAD 位置 + 屏蔽未来位置（防止信息泄露）

## 训练技巧

- 标签平滑 (Label Smoothing)
- 学习率动态调整 (ReduceLROnPlateau)
- 梯度裁剪 (Gradient Clipping)
- 早停机制 (Early Stopping)
