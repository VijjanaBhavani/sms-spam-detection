import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import pickle
df=pd.read_csv("mail_data.csv")
mail_dataa=df.where((pd.notnull(df)),'')
mail_dataa.loc[mail_dataa['Category']=='spam','Category']=0
mail_dataa.loc[mail_dataa['Category']=='ham','Category']=1
x=mail_dataa['Message']
y=mail_dataa['Category']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
feature_extraction=TfidfVectorizer(min_df=1,stop_words='english',lowercase=True)
x_train_features=feature_extraction.fit_transform(x_train)
x_test_features=feature_extraction.transform(x_test)
y_train=y_train.astype(int)
y_test=y_test.astype(int)
model=LogisticRegression()
model.fit(x_train_features,y_train)
pickle.dump(model,open("model.pkl","wb"))
pickle.dump(feature_extraction,open("feature_extraction.pkl","wb"))


