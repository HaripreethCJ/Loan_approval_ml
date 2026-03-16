# Step 5: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("Program started")

# Step 6: Load Dataset
data = pd.read_csv(r"C:\Users\DELL\Downloads\archive\train_u6lujuX_CVtuZ9i.csv")
print(data.head())

# Step 7: Understand the Datas

# Check dataset shape
print("Dataset Shape:", data.shape)

# Column names
print("Columns:", data.columns)

# Dataset info
print(data.info())

# Statistical summary
print(data.describe())
# Step 8: Check missing values
print(data.isnull().sum())

# Step 9: Fill missing values

data['Gender'].fillna(data['Gender'].mode()[0], inplace=True)
data['Married'].fillna(data['Married'].mode()[0], inplace=True)
data['Dependents'].fillna(data['Dependents'].mode()[0], inplace=True)
data['Self_Employed'].fillna(data['Self_Employed'].mode()[0], inplace=True)

data['LoanAmount'].fillna(data['LoanAmount'].mean(), inplace=True)
data['Loan_Amount_Term'].fillna(data['Loan_Amount_Term'].mode()[0], inplace=True)
data['Credit_History'].fillna(data['Credit_History'].mode()[0], inplace=True)

print("Missing values after cleaning:")
print(data.isnull().sum())

# Step 10: Convert categorical data to numbers

data.replace({
    'Loan_Status':{'Y':1,'N':0},
    'Gender':{'Male':1,'Female':0},
    'Married':{'Yes':1,'No':0},
    'Education':{'Graduate':1,'Not Graduate':0},
    'Self_Employed':{'Yes':1,'No':0},
    'Property_Area':{'Urban':2,'Semiurban':1,'Rural':0},
    'Dependents':{'0':0,'1':1,'2':2,'3+':3}
}, inplace=True)

print(data.head())

X = data.drop(columns=['Loan_ID','Loan_Status'], axis=1)
Y = data['Loan_Status']

print("Features:")
print(X.head())

print("Target:")
print(Y.head())

from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=2
)

print(X.shape, X_train.shape, X_test.shape)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

model.fit(X_train, Y_train)
from sklearn.metrics import accuracy_score

X_train_prediction = model.predict(X_train)
training_accuracy = accuracy_score(Y_train, X_train_prediction)

print("Training Accuracy:", training_accuracy)
X_test_prediction = model.predict(X_test)
test_accuracy = accuracy_score(Y_test, X_test_prediction)

print("Test Accuracy:", test_accuracy)
input_data = (1,1,0,1,0,5000,0,150,360,1,2)

input_data_as_numpy_array = np.asarray(input_data)
input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)

prediction = model.predict(input_data_reshaped)

if prediction[0] == 1:
    print("Loan Approved")
else:
    print("Loan Not Approved")