# Import libraries
import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer

from sklearn.model_selection import train_test_split

from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import accuracy_score


# STEP 1: Create dataset

data = {
    'Text': [
        'I love this movie',
        'This product is amazing',
        'I am very happy',
        'Excellent service',
        'Very good experience',

        'I hate this',
        'This is bad',
        'Worst product',
        'Very disappointed',
        'Terrible experience'
    ],

    'Sentiment': [
        'Positive',
        'Positive',
        'Positive',
        'Positive',
        'Positive',

        'Negative',
        'Negative',
        'Negative',
        'Negative',
        'Negative'
    ]
}


# STEP 2: Convert dictionary to table

df = pd.DataFrame(data)

print(df)


# STEP 3: Inputs and Outputs

X = df['Text']

y = df['Sentiment']


# STEP 4: Convert text into numbers

vectorizer = CountVectorizer()

X = vectorizer.fit_transform(X)


# STEP 5: Split training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# STEP 6: Create model

model = MultinomialNB()


# STEP 7: Train model

model.fit(X_train, y_train)


# STEP 8: Test model

prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("\nModel Accuracy:", accuracy)


# STEP 9: Take user input

user_text = input("\nEnter a sentence: ")


# STEP 10: Convert user text into numbers

user_data = vectorizer.transform([user_text])


# STEP 11: Predict sentiment

result = model.predict(user_data)

print("\nPredicted Sentiment:", result[0])