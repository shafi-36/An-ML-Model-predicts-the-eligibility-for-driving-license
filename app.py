import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
data =pd.read_csv('manual_dataset2.csv')
X = data[['age', 'height_cm',
          'eye_problem',
          'vision_score',
          'reaction_time']]

Y = data['eligible']
X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, Y_train)
Y_pred = model.predict(X_test)
accuracy = accuracy_score(Y_test, Y_pred)
st.title("Eligibility Prediction") 
st.write("Model Accuracy:",
         round(accuracy * 100, 2), "%")

age = st.number_input("Enter Age", min_value=1)

height = st.number_input("Enter Height (cm)", min_value=1)

eye_problem = st.selectbox(
    "Eye Problem",
    [0, 1]
)

vision_score = st.slider(
    "Vision Score",
    1, 10
)

reaction_time = st.number_input(
    "Reaction Time",
    min_value=0.0
)

if st.button("Predict"):

    user_data = pd.DataFrame({
        'age': [age],
        'height_cm': [height],
        'eye_problem': [eye_problem],
        'vision_score': [vision_score],
        'reaction_time': [reaction_time]
    })

    prediction = model.predict(user_data)

    if prediction[0] == 1:
        st.success(
            "YES - You're Eligible for license"
        )
    else:
        st.error(
            "NO - You're not Eligible.."
        )
