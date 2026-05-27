import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = pd.read_csv("manual_dataset2.csv")

X = data[['age', 'height_cm', 'eye_problem', 'vision_score', 'reaction_time']]
Y =data['eligible']

X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2, random_state=42)

model = LogisticRegression()

model.fit(X_train, Y_train)

Y_pred = model.predict(X_test)
accuracy = accuracy_score(Y_test, Y_pred)
print("\n Model Accuracy :", round(accuracy *100,2), "%" )
print("\n--- Driving License Eligibility Prediction ---")

age = int(input("Enter Age : "))
height = int(input("Enter Height (cm) : "))
eye_problem = int(input("Eye Problem? (0 = No, 1 = Yes) : "))
vision_score = int(input("Vision Score (1-10) : "))
reaction_time = float(input("Reaction Time : "))

user_data = pd.DataFrame({
   'age' : [age],
   'height_cm' :[height],
   'eye_problem' :[eye_problem],
   'vision_score' :[vision_score],
   'reaction_time':[reaction_time]
})
prediction = model.predict(user_data)

if prediction[0] ==1:
   print("\n YES - Eligible")

else:
  print("\n NO - Not eligible")