import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier,LogisticRegression
from sklearn.ensemble import RandomForestClassifier
#from lightgbm import LGBMClassifier
import numpy as np
from scipy import sparse


df_train = pd.read_csv('train_set.csv',sep='\t')
df_test = pd.read_csv('test_a.csv',sep='\t')

df_train['text_len'] = df_train['text'].apply(lambda x : len(x.split(' ')))
print(df_train['text_len'].describe())

# 词频1W
tfidfVector = TfidfVectorizer(ngram_range=(1,3),max_features=10000)
tfidfVector.fit(pd.concat([df_train['text'],df_test['text']],axis=0))

X_train = tfidfVector.transform(df_train['text'])
X_test = tfidfVector.transform(df_test['text'])

sparse.save_npz('x_train_tfidf.npz',X_train)
sparse.save_npz('x_test_tfidf.npz',X_test)
X_train = sparse.load_npz('x_train_tfidf.npz')
X_test = sparse.load_npz('x_test_tfidf.npz')

from sklearn.metrics import f1_score,accuracy_score

from sklearn.model_selection import train_test_split
x_train,x_val,y_train,y_val = train_test_split(X_train,df_train['label'].values,test_size=0.1)


clf = LogisticRegression()
clf.fit(x_train,y_train)
val_pred = clf.predict(x_val)
print("准确率为：", f1_score(y_val, val_pred, average='macro'))
predictions = clf.predict(X_test)