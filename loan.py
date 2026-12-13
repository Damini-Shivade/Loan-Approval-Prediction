import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv('loan_data_new.csv')
print(df)

print('Missing valuess  : ',df.isnull().sum())
print('Percentage : ', (df.isnull().mean())*100 )

df = pd.get_dummies(
    df,
    columns=[
        'Gender',
        'Education',
        'Home Onwership',
        'Loan Intent',
        'Previous Loan'
    ],
    dtype=int
)

model = LogisticRegression()
scale = StandardScaler()

numerical_col = [
    'Age',
    'Person Income',
    'Employee Experience',
    'Loan Amount',
    'Loan interest Rate',
    'Loan percentage',
    'Credit History',
    'Credit Score'
]

x = df.drop('Loan Status', axis=1)
y = df['Loan Status']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

x_train[numerical_col] = scale.fit_transform(x_train[numerical_col])
x_test[numerical_col] = scale.transform(x_test[numerical_col])

model.fit(x_train, y_train)
prediction_y = model.predict(x_test)

for p in prediction_y:
  if p == 1:
    print("Loan Accepted!")
  else:
    print("Loan Rejected!!")


print("Accuracy:", accuracy_score(y_test, prediction_y))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, prediction_y))

print("\nClassification Report:")
print(classification_report(y_test, prediction_y))