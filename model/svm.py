from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def train_model(X_train, y_train):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf", C=3.0, gamma="scale",
            probability=True, random_state=42
        ))
    ])
    model.fit(X_train, y_train)
    return model
