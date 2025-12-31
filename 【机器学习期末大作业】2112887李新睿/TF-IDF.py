import pandas as pd
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
import joblib

df = pd.read_csv('./data/train_set.csv',sep='\t')
df = df.sample(frac=1.0).reset_index(drop=True)

x=df['text']  #自变量
y=df['label']  #因变量

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=1) #划分测试集和训练集

# TF-IDF
tfidf_vectorizer = TfidfVectorizer(max_df=0.80, min_df=2)

# SVM Classifier
Svm = SGDClassifier()

# Logistic Regression Classifier 逻辑回归
Lr = LogisticRegression()

# Naive Bayes 朴素贝叶斯
Nb = MultinomialNB()


pipe = make_pipeline(tfidf_vectorizer, Svm)
#模型训练
pipe.fit(x_train, y_train)

y_pred = pipe.predict(x_test) #预测
print(y_pred)

print(metrics.classification_report(y_test, y_pred)) #评估

joblib.dump(pipe, './Model/SVM.pkl') #保存模型
