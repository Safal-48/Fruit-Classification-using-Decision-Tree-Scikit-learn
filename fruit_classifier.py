from sklearn import tree
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

print("=" * 50)
print("🍎 Fruit Classification using Decision Tree")
print("=" * 50)

features = [
    [150, 0],
    [170, 0],
    [130, 1],
    [120, 1]
]

labels = [
    "apple",
    "apple",
    "orange",
    "orange"
]

print("\nTraining the model...")

clf = tree.DecisionTreeClassifier()

clf.fit(features, labels)

print("✅ Model trained successfully!")

fruit1 = clf.predict([[160, 0]])
fruit2 = clf.predict([[115, 1]])

print("\nPrediction 1")
print("Weight : 160g")
print("Color  : Red")
print("Result :", fruit1[0], "🍎")

print("\nPrediction 2")
print("Weight : 115g")
print("Color  : Orange")
print("Result :", fruit2[0], "🍊")

plt.figure(figsize=(8,6))

plot_tree(
    clf,
    feature_names=["Weight", "Color"],
    class_names=["Apple", "Orange"],
    filled=True
)

plt.savefig("decision_tree.png")

print("\n📸 Decision tree saved as decision_tree.png")

plt.show()