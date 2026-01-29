'''
德语->英语翻译数据集
读取本地 /root/autodl-tmp/translator-transformer/data 下的文件
'''
import os
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator

# 配置本地数据路径
DATA_DIR = '/root/autodl-tmp/translator-transformer/data'
TRAIN_DE_PATH = os.path.join(DATA_DIR, 'train.de')
TRAIN_EN_PATH = os.path.join(DATA_DIR, 'train.en')

if not os.path.exists(TRAIN_DE_PATH) or not os.path.exists(TRAIN_EN_PATH):
    raise FileNotFoundError(f"找不到训练文件，请检查以下路径是否存在：\n{TRAIN_DE_PATH}\n{TRAIN_EN_PATH}")

# 创建分词器
try:
    de_tokenizer = get_tokenizer('spacy', language='de_core_news_sm')
    en_tokenizer = get_tokenizer('spacy', language='en_core_web_sm')
except OSError:
    print("正在下载 Spacy 语言包...")
    os.system('python -m spacy download de_core_news_sm')
    os.system('python -m spacy download en_core_web_sm')
    de_tokenizer = get_tokenizer('spacy', language='de_core_news_sm')
    en_tokenizer = get_tokenizer('spacy', language='en_core_web_sm')

# 读取本地文件
def read_text_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

print("正在读取本地数据...")
de_lines = read_text_file(TRAIN_DE_PATH)
en_lines = read_text_file(TRAIN_EN_PATH)

assert len(de_lines) == len(en_lines), f"德语({len(de_lines)})与英语({len(en_lines)})行数不一致！"

train_dataset = list(zip(de_lines, en_lines))
print(f"数据加载完成，共 {len(train_dataset)} 条样本")

# 特殊符号定义
UNK_SYM, PAD_SYM, BOS_SYM, EOS_SYM = '<unk>', '<pad>', '<bos>', '<eos>'
special_symbols = [UNK_SYM, PAD_SYM, BOS_SYM, EOS_SYM]

def yield_tokens(data_iter, tokenizer, index):
    for item in data_iter:
        yield tokenizer(item[index])

# 构建词表
print("正在构建德语词表...")
de_vocab = build_vocab_from_iterator(
    yield_tokens(train_dataset, de_tokenizer, 0),
    specials=special_symbols,
    special_first=True
)
de_vocab.set_default_index(de_vocab[UNK_SYM])

print("正在构建英语词表...")
en_vocab = build_vocab_from_iterator(
    yield_tokens(train_dataset, en_tokenizer, 1),
    specials=special_symbols,
    special_first=True
)
en_vocab.set_default_index(en_vocab[UNK_SYM])

# 特殊 token ID
UNK_IDX = de_vocab[UNK_SYM]
PAD_IDX = de_vocab[PAD_SYM]
BOS_IDX = de_vocab[BOS_SYM]
EOS_IDX = de_vocab[EOS_SYM]

# 句子预处理函数
def de_preprocess(de_sentence):
    tokens = de_tokenizer(de_sentence)
    tokens = [BOS_SYM] + tokens + [EOS_SYM]
    ids = de_vocab(tokens)
    return tokens, ids

def en_preprocess(en_sentence):
    tokens = en_tokenizer(en_sentence)
    tokens = [BOS_SYM] + tokens + [EOS_SYM]
    ids = en_vocab(tokens)
    return tokens, ids


if __name__ == '__main__':
    print('de vocab size:', len(de_vocab))
    print('en vocab size:', len(en_vocab))
    print(f"PAD_IDX: {PAD_IDX}, BOS_IDX: {BOS_IDX}, EOS_IDX: {EOS_IDX}")

    if len(train_dataset) > 0:
        de_sample, en_sample = train_dataset[0]
        print('-' * 20)
        print('原始德语:', de_sample)
        print('原始英语:', en_sample)
        print('德语处理后:', de_preprocess(de_sample))
        print('英语处理后:', en_preprocess(en_sample))