import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def preprocess(df):
    df = df.copy()
    df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.')
    df['Title'] = df['Title'].replace({'Mme': 'Mrs', 'Mlle': 'Miss', 'Ms': 'Miss'})
    df['Title'] = df['Title'].replace(['Rev', 'Dr', 'Col', 'Major', 'Don', 'Capt', 'Jonkheer'], 'Rare')
    df['Age'] = df.groupby(['Title', 'Parch'])['Age'].transform(lambda x: x.fillna(x.median()))
    df['Age'] = df.groupby('Title')['Age'].transform(lambda x: x.fillna(x.median()))
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    df['Fare'] = pd.qcut(df['Fare'], q=4, labels=[0, 1, 2, 3]).astype(int)
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    df = pd.get_dummies(df, columns=['Embarked', 'Title'], drop_first=True)
    df.drop(columns=['Name', 'Ticket', 'Cabin', 'PassengerId'], inplace=True, errors='ignore')
    return df

# train
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

train_processed = preprocess(train)
X = train_processed.drop(columns=['Survived'])
Y = train_processed['Survived']

# align test to train columns
test_ids = test['PassengerId']
test_processed = preprocess(test)
test_processed = test_processed.reindex(columns=X.columns, fill_value=0)

# train on full training data for submission
model = RandomForestClassifier(
    n_estimators=500,
    max_depth=6,
    min_samples_split=10,
    min_samples_leaf=4,
    random_state=16
)
model.fit(X, Y)

# local validation
from sklearn.model_selection import cross_val_score
scores = cross_val_score(model, X, Y, cv=5)
print(f'CV Accuracy: {scores.mean():.2f} (+/- {scores.std():.2f})')


submission = pd.DataFrame({'PassengerId': test_ids, 'Survived': model.predict(test_processed)})
submission.to_csv('submission.csv', index=False)
print("submission.csv saved")