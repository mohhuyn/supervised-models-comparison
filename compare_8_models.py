import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Perceptron, SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# %% Data: 569 real tumors, 30 measurements each
data = datasets.load_breast_cancer()
X = data.data
y = 1 - data.target                 # 0 = benign, 1 = malignant (cancer)
print("Shape:", X.shape, "- benign, malignant:", np.bincount(y))

# %% Split, then same scale
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1, stratify=y)
sc = StandardScaler()
sc.fit(X_train)
X_train_std = sc.transform(X_train)
X_test_std = sc.transform(X_test)

# %% The 8 models
models = {
    "Perceptron": Perceptron(random_state=1),
    "Adaline": SGDClassifier(loss="squared_error", penalty=None, eta0=0.001,
                             learning_rate="constant", random_state=1),
    "Logistic regression": LogisticRegression(),
    "Linear SVM": SVC(kernel="linear"),
    "Kernel SVM": SVC(kernel="rbf"),
    "Decision tree": DecisionTreeClassifier(random_state=1),
    "Random forest": RandomForestClassifier(random_state=1),
    "KNN": KNeighborsClassifier(n_neighbors=5),
}

# %% Train and test each model
names, scores = [], []
for name, model in models.items():
    model.fit(X_train_std, y_train)
    y_pred = model.predict(X_test_std)
    train = model.score(X_train_std, y_train) * 100
    test = model.score(X_test_std, y_test) * 100
    missed = np.sum((y_test == 1) & (y_pred == 0))      # cancer, but the model says benign
    print(f"{name:20s} train {train:5.1f} %   test {test:5.1f} %   "
          f"missed cancers: {missed} out of {np.sum(y_test == 1)}")
    names.append(name)
    scores.append(test)

# %% Figure
plt.figure(figsize=(8, 5))
bars = plt.barh(names[::-1], scores[::-1], color="mediumpurple")
plt.bar_label(bars, fmt="%.1f %%", padding=4)
plt.xlim(0, 112)
plt.xlabel("Test accuracy (%)")
plt.title("8 models on the breast cancer data")
plt.tight_layout()
plt.savefig("compare_8_models.png", dpi=130)
plt.show()
