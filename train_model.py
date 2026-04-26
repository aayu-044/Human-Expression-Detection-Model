import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

print("1. Loading dataset...")
# Read normally so Pandas knows the top row contains text headers, not data
df = pd.read_csv('gesture_dataset.csv')

# Bulletproof splitting based on column position
# y gets Column 0 (gesture names). X gets Columns 1 through 63 (coordinates).
X = df.iloc[:, 1:]
y = df.iloc[:, 0]

print("2. Splitting data into training and testing sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("3. Training the Random Forest AI...")
model = RandomForestClassifier(n_estimators=100, random_state=42)

# .values feeds raw numbers to the AI, keeping your terminal warning-free
model.fit(X_train.values, y_train)

print("4. Evaluating model...")
y_pred = model.predict(X_test.values)
accuracy = accuracy_score(y_test, y_pred)
print(f"--> AI Accuracy: {accuracy * 100:.2f}%")

print("5. Saving the model...")
with open('gesture_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Done! Saved as 'gesture_model.pkl'.")