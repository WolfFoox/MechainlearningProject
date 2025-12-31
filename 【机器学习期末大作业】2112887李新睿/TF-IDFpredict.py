import joblib
import pandas as pd


test=pd.read_csv('./data/test_a.csv',sep='\t')#读取测试数据
t=test['text']#将数据提取出来

SVM=joblib.load('./Model/SVM.pkl') #加载模型

y_pred=SVM.predict(t) #对测试集进行预测并将结果放到y_pred中

#保持预测结果，并转换为.csv文件
df = pd.DataFrame()
df['label']=y_pred
df.to_csv("./predict_result/TF-IDF.csv", encoding='utf-8',index=None)