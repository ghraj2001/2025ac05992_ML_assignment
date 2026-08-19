from sklearn.tree import DecisionTreeClassifier

def train_model(X_train, y_train):
    model = DecisionTreeClassifier(max_depth=20, min_samples_leaf=2, random_state=42)
    model.fit(X_train, y_train)
    return model
