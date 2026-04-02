import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt


print("Loading Iris dataset...")
iris = load_iris()
X = iris.data  # Features
y = iris.target  # Target (species)

print(f"Dataset shape: {X.shape}")
print(f"Species names: {iris.target_names}")


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

print("\nTraining Decision Tree classifier...")
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {accuracy:.2%}")

# Print detailed report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Confusion Matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Visualize results
plt.figure(figsize=(10, 4))

# Plot 1: Accuracy
plt.subplot(1, 2, 1)
plt.bar(['Accuracy'], [accuracy], color='green', alpha=0.7)
plt.ylim([0, 1])
plt.ylabel('Score')
plt.title('Model Accuracy')
plt.text(0, accuracy + 0.02, f'{accuracy:.2%}', ha='center', fontsize=12)

# Plot 2: Feature Importance
plt.subplot(1, 2, 2)
feature_importance = model.feature_importances_
plt.bar(iris.feature_names, feature_importance, color='blue', alpha=0.7)
plt.ylabel('Importance')
plt.title('Feature Importance')
plt.xticks(rotation=45, ha='right')

plt.tight_layout()
plt.savefig('iris_results.png')
plt.show()

print("\n✅ Results saved to 'iris_results.png'")