import matplotlib.pyplot as plt

# Latest test accuracy results
models = ["CNN", "MobileNetV2 V2", "MobileNetV2 V3"]
accuracy = [69.71, 69.45, 54.36]

plt.figure(figsize=(8, 5))
plt.bar(models, accuracy)

plt.title("CNN and MobileNetV2 Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Test Accuracy (%)")
plt.ylim(0, 100)

for i, value in enumerate(accuracy):
    plt.text(i, value + 1, f"{value}%")

plt.savefig("latest_accuracy_comparison.png")
plt.show()