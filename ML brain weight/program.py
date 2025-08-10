import pandas as pd
from sklearn import linear_model
from sklearn.model_selection import train_test_split
import numpy as np


data = pd.read_csv('headbrain.csv')

size =np.array(data["HeadSize(cm^3)"])
size = size.reshape(-1, 1)

weight = np.array(data["BrainWeight(grams)"])
weight = weight.reshape(-1, 1)

xtrain,xtest,ytrain,ytest =train_test_split(size,weight,test_size=0.2)



model = linear_model.LinearRegression()
model.fit(xtrain,ytrain)
accuracy = model.score(xtest,ytest)
print("coef",model.coef_)
print("intercepts",model.intercept_)
print("accuracy ",accuracy* 100)


testvals = model.predict(xtest)
error=[]

for i , testval in enumerate(testvals):
    error.append(ytest[i]-testval)
    print(f'actual:{ytest[i]} prediction:{int(testval)} error:{int(error[i])}')
