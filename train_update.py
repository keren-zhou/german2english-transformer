'''
德语->英语翻译模型训练脚本
针对过拟合问题优化版本
'''
import torch
from torch import nn
import os
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.tensorboard import SummaryWriter 
from tqdm import tqdm

from dataset import en_preprocess, de_preprocess, en_vocab, de_vocab, PAD_IDX
from transformer import Transformer
from config import SEQ_MAX_LEN, DEVICE 

# ==========================================
#        核心配置区域
# ==========================================
CONFIG = {
    # 路径配置
    'data_dir': '/root/autodl-tmp/translator-transformer/data',
    'log_dir':  '/root/autodl-tmp/translator-transformer/logs/transformer_experiment',
    'ckpt_dir': 'checkpoints',

    # 模型参数 (平衡配置)
    'n_blocks': 3,
    'emb_size': 256,
    'q_k_v_size': 32,
    'f_size': 512,           # 降低前馈层维度
    'head': 8,
    'dropout': 0.3,          # 增加 dropout

    # 训练超参数
    'batch_size': 256,
    'learning_rate': 3e-4,   # 降低学习率
    'weight_decay': 1e-3,    # 增大权重衰减
    'epochs': 300,
    'patience': 20,
    'label_smoothing': 0.1,
    'grad_clip': 1.0,
    'num_workers': 8,
}


class De2EnDataset(Dataset):
    def __init__(self, de_path, en_path):
        super().__init__()
        self.enc_x = []
        self.dec_x = []
        
        print(f">>> 正在加载数据: {os.path.basename(de_path)} ...")
        with open(de_path, 'r', encoding='utf-8') as f_de, \
             open(en_path, 'r', encoding='utf-8') as f_en:
            
            for de, en in zip(f_de, f_en):
                de, en = de.strip(), en.strip()
                if not de or not en: 
                    continue
                
                _, de_ids = de_preprocess(de)
                _, en_ids = en_preprocess(en)
                
                if len(de_ids) > SEQ_MAX_LEN or len(en_ids) > SEQ_MAX_LEN:
                    continue 
                    
                self.enc_x.append(de_ids)
                self.dec_x.append(en_ids)
        print(f">>> 加载完成！样本数: {len(self.enc_x)}")
    
    def __len__(self): 
        return len(self.enc_x)
    
    def __getitem__(self, index): 
        return self.enc_x[index], self.dec_x[index]


def collate_fn(batch):
    enc_x_batch = [torch.tensor(x, dtype=torch.long) for x, _ in batch]
    dec_x_batch = [torch.tensor(y, dtype=torch.long) for _, y in batch]
    return (pad_sequence(enc_x_batch, batch_first=True, padding_value=PAD_IDX),
            pad_sequence(dec_x_batch, batch_first=True, padding_value=PAD_IDX))


def evaluate(model, val_loader, loss_fn):
    model.eval() 
    total_loss = 0
    with torch.no_grad():
        for pad_enc_x, pad_dec_x in val_loader:
            pad_enc_x, pad_dec_x = pad_enc_x.to(DEVICE), pad_dec_x.to(DEVICE)
            real_dec_z = pad_dec_x[:, 1:]
            input_dec_x = pad_dec_x[:, :-1]
            
            dec_z = model(pad_enc_x, input_dec_x)
            loss = loss_fn(dec_z.reshape(-1, dec_z.size(-1)), real_dec_z.reshape(-1))
            total_loss += loss.item()
    return total_loss / len(val_loader)


if __name__ == '__main__':
    os.makedirs(CONFIG['ckpt_dir'], exist_ok=True)
    os.makedirs(CONFIG['log_dir'], exist_ok=True)
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    
    writer = SummaryWriter(CONFIG['log_dir'])

    TRAIN_DE = os.path.join(CONFIG['data_dir'], 'train.de')
    TRAIN_EN = os.path.join(CONFIG['data_dir'], 'train.en')
    VAL_DE   = os.path.join(CONFIG['data_dir'], 'val.de')
    VAL_EN   = os.path.join(CONFIG['data_dir'], 'val.en')

    train_ds = De2EnDataset(TRAIN_DE, TRAIN_EN)
    val_ds   = De2EnDataset(VAL_DE, VAL_EN)

    train_loader = DataLoader(
        train_ds, batch_size=CONFIG['batch_size'], shuffle=True, 
        num_workers=CONFIG['num_workers'], persistent_workers=True, pin_memory=True, 
        collate_fn=collate_fn, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=CONFIG['batch_size'], shuffle=False, 
        num_workers=CONFIG['num_workers'] // 2, persistent_workers=True, pin_memory=True, 
        collate_fn=collate_fn
    )

    model = Transformer(
        enc_vocab_size=len(de_vocab), 
        dec_vocab_size=len(en_vocab), 
        emb_size=CONFIG['emb_size'], 
        q_k_size=CONFIG['q_k_v_size'], 
        v_size=CONFIG['q_k_v_size'], 
        f_size=CONFIG['f_size'], 
        head=CONFIG['head'], 
        nblocks=CONFIG['n_blocks'], 
        dropout=CONFIG['dropout'], 
        seq_max_len=SEQ_MAX_LEN
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[INFO] 当前模型参数量: {total_params:,}")
    print(f"[INFO] 训练设备: {DEVICE}")

    ckpt_path = os.path.join(CONFIG['ckpt_dir'], 'last.pth')
    if os.path.exists(ckpt_path):
        try:
            model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
            print(">>> 成功加载上次训练的权重")
        except RuntimeError as e:
            print(f"!!! 模型结构已改变，无法加载旧权重: {e}")

    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=CONFIG['label_smoothing'])
    
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=CONFIG['learning_rate'], 
        betas=(0.9, 0.98), 
        eps=1e-9, 
        weight_decay=CONFIG['weight_decay']
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    best_val_loss = float('inf')
    trigger_times = 0

    for epoch in range(CONFIG['epochs']):
        model.train()
        train_loss_sum = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", postfix={'loss': 0.0})
        
        for pad_enc_x, pad_dec_x in pbar:
            pad_enc_x, pad_dec_x = pad_enc_x.to(DEVICE), pad_dec_x.to(DEVICE)
            real_dec_z = pad_dec_x[:, 1:]
            input_dec_x = pad_dec_x[:, :-1]

            optimizer.zero_grad()
            dec_z = model(pad_enc_x, input_dec_x)
            loss = loss_fn(dec_z.reshape(-1, dec_z.size(-1)), real_dec_z.reshape(-1))
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CONFIG['grad_clip'])
            optimizer.step()

            train_loss_sum += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = train_loss_sum / len(train_loader)
        avg_val_loss = evaluate(model, val_loader, loss_fn)
        
        # 打印训练/验证差距，监控过拟合
        gap = avg_val_loss - avg_train_loss
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"==> Epoch {epoch} | Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f} | Gap: {gap:.4f} | LR: {current_lr:.6f}")
        
        writer.add_scalar('Loss/Train', avg_train_loss, epoch)
        writer.add_scalar('Loss/Validation', avg_val_loss, epoch)
        writer.add_scalar('Loss/Gap', gap, epoch)
        writer.add_scalar('Learning_Rate', current_lr, epoch)

        torch.save(model.state_dict(), os.path.join(CONFIG['ckpt_dir'], 'last.pth'))

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            trigger_times = 0
            torch.save(model.state_dict(), os.path.join(CONFIG['ckpt_dir'], 'best.pth'))
            print(f">>> [新纪录] Val Loss 降至 {best_val_loss:.4f}，模型已保存！")
        else:
            trigger_times += 1
            print(f">>> Val Loss 未下降 ({trigger_times}/{CONFIG['patience']})")
            
        if trigger_times >= CONFIG['patience']:
            print(">>> 早停触发，训练结束。")
            break

    writer.close()
    print(f"\n训练完成！最佳验证损失: {best_val_loss:.4f}")