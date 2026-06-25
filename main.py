import pandas as pd
import tkinter as tk
from tkinter import messagebox

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

print("=" * 60)
print("      SPAM EMAIL CLASSIFIER")
print("=" * 60)

# Load Dataset
print("\nLoading Dataset...")

# Use the local dataset file in this folder
data = pd.read_csv("data.csv")

print(data.head())

# Features and Labels
X = data["message"]
y = data["label"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Convert Text into Numbers
vectorizer = TfidfVectorizer(stop_words="english")

X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)

# Train Model
print("\nTraining Model...")

model = MultinomialNB()

model.fit(X_train_vector, y_train)

# Prediction
predictions = model.predict(X_test_vector)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy :", round(accuracy * 100, 2), "%")

print("\nClassification Report:\n")
print(classification_report(y_test, predictions))

# --------------------------
# Test New Emails
# --------------------------

print("\nSample Predictions\n")

sample_emails = [

    "Congratulations! You have won a free iPhone.",

    "Can we meet tomorrow morning for the project discussion?",

    "Claim your cash reward now.",

    "Your Amazon order has been shipped successfully.",

    "Exclusive offer! Click here to win money."

]

sample_vectors = vectorizer.transform(sample_emails)

results = model.predict(sample_vectors)

for email, result in zip(sample_emails, results):
    print("---------------------------------------------")
    print("Email :", email)
    print("Prediction :", result.upper())

print("\nProgram Finished Successfully.")
print("\nLaunching GUI...\n")

# --------------------------
# GUI for custom email input
# --------------------------

def classify_email():
    email_text = email_input.get("1.0", tk.END).strip()
    if not email_text:
        messagebox.showwarning("Input Required", "Please type an email message to classify.")
        return

    email_vector = vectorizer.transform([email_text])
    prediction = model.predict(email_vector)[0]
    result_label.config(text=f"Prediction : {prediction.upper()}")
    result_label.config(fg="red" if prediction.lower() == "spam" else "green")

root = tk.Tk()
root.title("Spam Email Classifier")
root.geometry("700x500")
root.resizable(False, False)

header_label = tk.Label(root, text="Enter your email message below:", font=("Arial", 14))
header_label.pack(pady=(20, 10))

email_input = tk.Text(root, height=10, width=80, font=("Arial", 12))
email_input.pack(padx=20)

check_button = tk.Button(root, text="Check Spam", command=classify_email, font=("Arial", 12), bg="#4CAF50", fg="white")
check_button.pack(pady=15)

result_label = tk.Label(root, text="Prediction : ", font=("Arial", 16, "bold"))
result_label.pack(pady=10)

accuracy_label = tk.Label(root, text=f"Model accuracy: {round(accuracy * 100, 2)}%", font=("Arial", 12))
accuracy_label.pack(pady=(0, 20))

root.mainloop()