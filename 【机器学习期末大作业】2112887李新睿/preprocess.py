import pandas as pd

#Pandas读取数据的代码
train_df = pd.read_csv('【机器学习期末大作业】2112887李新睿/data/train_set.csv',sep='\t')
df_test = pd.read_csv('【机器学习期末大作业】2112887李新睿/data/test_a.csv',sep='\t')

#查看前5行数据
print(train_df.head())
print(df_test.head())
#统计每一类的文本数量
print(train_df['label'].value_counts())

#数据可视化
train_df['text_len'] = train_df['text'].apply(lambda x : len(x.split(' ')))
import matplotlib.pyplot as plt

plt.hist(train_df['text_len'],bins=200)
plt.xlabel('text char count')
plt.title('char count')
plt.show()

train_df['label'].value_counts().plot(kind='bar')
plt.title('class count')
plt.xlabel('category')
plt.show()


#打印下长度的分布
print(train_df['text_len'].describe())




