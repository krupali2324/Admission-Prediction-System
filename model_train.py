import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.metrics import r2_score,mean_absolute_error

df=pd.read_csv("admission_predict.csv")

print(df.isnull().sum())

x=df[["GRE Score","TOEFL Score","University Rating","SOP","LOR ","CGPA","Research"]]
y=df["Chance of Admit "]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=11)

print(x_train)
print(y_test)

model=LinearRegression()
model.fit(x_train,y_train)

pre=model.predict(x_test)
result=r2_score(y_test,pre)

print("r2_score :",result)

print("mae :",mean_absolute_error(y_test,pre))



GRE_Score =float(input("emter GRE_Score : "))

TOEFL_Score =float(input("emter TOEFL_Score :"))

University_Rating =float(input("emter University_Rating : "))

SOP=float(input("emter SOP : "))

LOR =float(input("emter LOR :"))

CGPA=float(input("emter CGPA : "))

Research=float(input("emter Research : "))

result= model.predict([[GRE_Score,TOEFL_Score,University_Rating,SOP,LOR ,CGPA,Research]])[0]
print("coa :" , result)



