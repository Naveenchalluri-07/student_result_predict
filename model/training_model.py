import os
import joblib
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score,recall_score,f1_score


#Load The Data
df =pd.read_csv("dataset/student_academic_performance.csv") 


#seprate  fetures aand target

X = df[["gender","study_hours_per_week","attendance_pct","assignments_completed_pct","internal_marks","extracurricular","internet_access"]]
y =df['passed']


#columns to  be defined
categorical_features = x=['gender', 'extracurricular', 'internet_access']
numerical_features = ['study_hours_per_week', 'attendance_pct', 'assignments_completed_pct', 'internal_marks']


#preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('categorical', OrdinalEncoder(), categorical_features),
        ('numerical', StandardScaler(), numerical_features)
    ]
)

#creating  Ml Pipeline

model = Pipeline(
    [
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000,))

    ]

)

# now splite dataset

X_train,X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42 ,stratify=y)

#training model
model.fit(X_train, y_train)

y_pred =model.predict(X_test)

print(y_pred)

# Model Evaluation
ac_sc = accuracy_score(y_test, y_pred)
pre_sc = precision_score(y_test, y_pred)
rec_sc = recall_score(y_test, y_pred)
f1_sc = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test,y_pred,labels=model.classes_)
cr= classification_report(y_test, y_pred)

print("model Training Completed")
print("Accuracy:", ac_sc)
print("Precision:",pre_sc)
print("Recall:", rec_sc)
print("F1 Score:", f1_sc)
print("confusion_matrix", cm)
print("classification_report",cr)

#save the model 
os.makedirs('model',exist_ok=True)
joblib.dump(model,'model/student_predict_model.pkl')
print("Model Saved Successfully!!")