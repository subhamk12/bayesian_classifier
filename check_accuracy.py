import pandas as pd
import numpy as np

df=pd.read_csv("predict_better.csv")
score=0
total=len(df)
for i in range(len(df)):
  if(df["label"][i]==df["Predicted"][i]):
    score+=1
print("accuracy is ",score/total)