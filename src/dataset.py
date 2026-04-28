import torch
from torch.utils.data import DataLoader

from config import *

from datasets import load_from_disk


# 获取DataLoader的函数
def get_dataloader(train=True):
    path = str(PROCESSED_DATA_DIR / ('train' if train else 'test'))
    dataset = load_from_disk(path)
    dataset.set_format( type='torch' )
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    return dataloader

if __name__ == '__main__':
    train_dataloader = get_dataloader(train=True)
    test_dataloader = get_dataloader(train=False)

    for batch in train_dataloader:
        for k, v in batch.items():
            print(k, ' → ', v.shape)
        break
    """
    input_ids  →  torch.Size([16, 128])   一个batch是16条文本，每条文本都统一处理成长度 128。此时还未做词嵌入
    token_type_ids  →  torch.Size([16, 128])   BERT 里用来区分“句子 A”和“句子 B”的。
    attention_mask  →  torch.Size([16, 128])   哪些位置是真实 token，哪些位置是 padding 补出来的。
    labels  →  torch.Size([16])  文本分类任务是“一条文本一个标签”，不是“每个 token 一个标签”。,所以不是[16, 128]
    """