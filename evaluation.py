import torchtext
torchtext.disable_torchtext_deprecation_warning()

import torch
from dataset import de_preprocess, train_dataset, BOS_IDX, EOS_IDX, UNK_IDX, PAD_IDX, en_vocab, de_vocab
from transformer import Transformer
from config import DEVICE, SEQ_MAX_LEN

# 模型参数 (需要与 train_update.py 中的 CONFIG 保持一致)
MODEL_CONFIG = {
    'n_blocks': 3,
    'emb_size': 256,
    'q_k_v_size': 32,
    'f_size': 512,
    'head': 8,
    'dropout': 0.3,
}


def load_model(ckpt_path='checkpoints/best.pth'):
    """加载训练好的模型"""
    model = Transformer(
        enc_vocab_size=len(de_vocab),
        dec_vocab_size=len(en_vocab),
        emb_size=MODEL_CONFIG['emb_size'],
        q_k_size=MODEL_CONFIG['q_k_v_size'],
        v_size=MODEL_CONFIG['q_k_v_size'],
        f_size=MODEL_CONFIG['f_size'],
        head=MODEL_CONFIG['head'],
        nblocks=MODEL_CONFIG['n_blocks'],
        dropout=MODEL_CONFIG['dropout'],
        seq_max_len=SEQ_MAX_LEN
    ).to(DEVICE)
    
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()
    print(f">>> 模型加载成功: {ckpt_path}")
    return model


def translate(transformer, de_sentence):
    """德语翻译到英语"""
    de_tokens, de_ids = de_preprocess(de_sentence)
    if len(de_tokens) > SEQ_MAX_LEN:
        raise ValueError(f'不支持超过{SEQ_MAX_LEN}的句子')

    enc_x_batch = torch.tensor([de_ids], dtype=torch.long).to(DEVICE)
    encoder_z = transformer.encode(enc_x_batch)

    en_token_ids = [BOS_IDX]
    while len(en_token_ids) < SEQ_MAX_LEN:
        dec_x_batch = torch.tensor([en_token_ids], dtype=torch.long).to(DEVICE)
        decoder_z = transformer.decode(dec_x_batch, encoder_z, enc_x_batch)
        next_token_probs = decoder_z[0, dec_x_batch.size(-1) - 1, :]
        next_token_id = torch.argmax(next_token_probs)
        en_token_ids.append(next_token_id)

        if next_token_id == EOS_IDX:
            break

    en_token_ids = [id for id in en_token_ids if id not in [BOS_IDX, EOS_IDX, UNK_IDX, PAD_IDX]]
    en_tokens = en_vocab.lookup_tokens(en_token_ids)
    return ' '.join(en_tokens)


if __name__ == '__main__':
    transformer = load_model('checkpoints/best.pth')
    
    # 测试翻译
    test_sentences = [
        'Zwei Männer unterhalten sich mit zwei Frauen',
        'Ein Mann schläft.',
        'Die Kinder spielen im Park.',
    ]
    
    print("\n" + "="*50)
    for de_sent in test_sentences:
        en_sent = translate(transformer, de_sent)
        print(f"德语: {de_sent}")
        print(f"英语: {en_sent}")
        print("-"*50)
    
    # 测试训练数据中的样本
    print("\n>>> 测试训练集样本:")
    for i in range(5):
        de, en_ref = train_dataset[i]
        en_pred = translate(transformer, de)
        print(f"[{i}] 德语: {de}")
        print(f"    参考: {en_ref}")
        print(f"    翻译: {en_pred}")
        print()