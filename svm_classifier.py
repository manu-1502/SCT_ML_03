import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

dataset_path = dataset_path = "C:/Users/S Manojna/Downloads/cats_dogs_mini"
IMG_SIZE = 64

X = []
y = []

for label, folder in enumerate(['cats', 'dogs']):
    folder_path = os.path.join(dataset_path, folder)
    for filename in os.listdir(folder_path):
        img_path = os.path.join(folder_path, filename)
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        X.append(img.flatten())
        y.append(label)

X = np.array(X)
y = np.array(y)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = SVC(kernel='linear')
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Cat", "Dog"]))
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
