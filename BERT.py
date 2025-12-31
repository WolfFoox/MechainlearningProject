import torch
from transformers import BertTokenizer, BertForSequenceClassification
from torch.utils.data import DataLoader

from sklearn.metrics import f1_score

import pandas as pd

#Pandas读取数据的代码
train_df = pd.read_csv('train_set.csv', sep='\t')
df_test = pd.read_csv('test_a.csv',sep='\t')

#查看前5行数据
#print(train_df.head())
print(df_test.head())

# 数据准备
train_texts = train_df['text']  # 训练集文本列表
train_labels = train_df['label']  # 训练集标签列表
test_texts = df_test['text']  # 测试集文本列表
#test_labels = df_test[]  # 测试集标签列表

print(train_texts.head())
print(train_texts)

# Token化
#tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
#train_encodings = tokenizer(train_texts, truncation=True, padding=True)
#test_encodings = tokenizer(test_texts, truncation=True, padding=True)


class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


train_dataset = CustomDataset(train_encodings, train_labels)
test_dataset = CustomDataset(test_encodings, test_labels)

# 模型构建
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=14)

# Fine-tuning微调
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
model.to(device)
model.train()

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

for epoch in range(3):  # 训练3个epoch
    for batch in train_loader:
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()

# 预测和评估
model.eval()
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

with torch.no_grad():
    predictions = []
    for batch in test_loader:
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

        for text in test_texts:
            inputs = tokenizer.encode_plus(text, add_special_tokens=True, padding='max_length', truncation=True,
                                           max_length=128, return_tensors='pt')

            input_ids = inputs['input_ids']  # 输入的编码序列
            attention_mask = inputs['attention_mask']  # 注意力掩码

            outputs = model(input_ids, attention_mask=attention_mask)
            predictions.append(outputs.logits.argmax(dim=1))

print(predictions)