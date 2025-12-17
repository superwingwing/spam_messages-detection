import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# -------------------------------
# 1. Load dataset
# -------------------------------
data = pd.read_csv("data.csv")
print("Columns in CSV:", data.columns.tolist())

# -------------------------------
# 2. Drop empty rows
# -------------------------------
data = data.dropna(subset=["v1", "v2"])

# -------------------------------
# 3. Map labels
# -------------------------------
data["label"] = data["v1"].map({"ham": 0, "spam": 1})
data = data.dropna(subset=["label"])

# -------------------------------
# 4. Clean text
# -------------------------------
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()                       # lowercase
    text = re.sub(r"http\S+", "", text)       # remove URLs
    text = re.sub(r"[^a-z\s]", "", text)     # remove punctuation/numbers
    text = text.strip()
    return text

data["clean_text"] = data["v2"].apply(clean_text)
data = data[data["clean_text"] != ""]        # remove empty messages after cleaning

# -------------------------------
# 5. Convert text to numbers
# -------------------------------
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(data["clean_text"])
y = data["label"]

# -------------------------------
# 6. Split data into train/test
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 7. Train the model
# -------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -------------------------------
# 8. Evaluate the model
# -------------------------------
y_pred = model.predict(X_test)
print("\n--- Model Evaluation ---")
print(classification_report(y_test, y_pred))

# -------------------------------
# 9. Predict a new message
# -------------------------------
def predict_message(message):
    message_clean = clean_text(message)
    if message_clean == "":
        return "Invalid message"
    message_vec = vectorizer.transform([message_clean])
    prediction = model.predict(message_vec)
    return "Spam Message" if prediction[0] == 1 else "It is not a Spam Message"

# -------------------------------
# 11. Read and predict from a text file
# -------------------------------
try:
    with open("message.txt", "r", encoding="utf-8") as f:
        file_message = f.read()
        print("\nMessage from file:", file_message)
        print("Prediction:", predict_message(file_message))
except FileNotFoundError:
    print("\nNo message.txt file found. Create one to test file input.")
