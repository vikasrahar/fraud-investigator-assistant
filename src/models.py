"""Six ways to score a payment: five classic algorithms and a small PyTorch network."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


class IsolationScorer:
    """Unsupervised: it never sees the labels. A higher score means a stranger payment."""

    def __init__(self):
        self.model = IsolationForest(n_estimators=200, random_state=1, n_jobs=-1)

    def fit(self, X, y=None):
        self.model.fit(X)
        scores = -self.model.score_samples(X)
        self.low, self.high = np.quantile(scores, [0.01, 0.999])
        return self

    def predict_proba(self, X):
        scores = (-self.model.score_samples(X) - self.low) / (self.high - self.low + 1e-9)
        scores = np.clip(scores, 0, 1)
        return np.column_stack([1 - scores, scores])


class TorchNetwork:
    """A small neural network: two hidden layers, with fraud examples counted more."""

    def __init__(self, hidden=(64, 32), epochs=25, learning_rate=0.001, batch_size=1024,
                 patience=5, seed=1):
        self.hidden, self.epochs, self.learning_rate = list(hidden), epochs, learning_rate
        self.batch_size, self.patience, self.seed = batch_size, patience, seed

    def _prepare(self, X):
        import torch
        scaled = (np.asarray(X, dtype="float32") - self.mean) / self.spread
        return torch.tensor(np.clip(scaled, -10, 10), dtype=torch.float32)

    def fit(self, X, y, X_valid=None, y_valid=None):
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype="float32")
        self.mean = X.mean(axis=0)
        self.spread = X.std(axis=0) + 1e-6
        data, target = self._prepare(X), torch.tensor(np.asarray(y), dtype=torch.float32)

        layers, width = [], X.shape[1]
        for size in self.hidden:
            layers += [nn.Linear(width, size), nn.ReLU()]
            width = size
        self.net = nn.Sequential(*layers, nn.Linear(width, 1))
        fraud, honest = float(target.sum()), float(len(target) - target.sum())
        loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min(honest / max(fraud, 1.0), 100.0)))
        optimiser = torch.optim.Adam(self.net.parameters(), lr=self.learning_rate)

        best_score, best_state, waited = -1.0, None, 0
        self.history = []
        for epoch in range(self.epochs):
            self.net.train()
            order = rng.permutation(len(data))
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                optimiser.zero_grad()
                loss = loss_function(self.net(data[batch]).squeeze(1), target[batch])
                loss.backward()
                optimiser.step()
            if X_valid is not None:
                score = average_precision_score(y_valid, self.predict_proba(X_valid)[:, 1])
                self.history.append(round(float(score), 4))
                if score > best_score:
                    best_score, waited = score, 0
                    best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                else:
                    waited += 1
                    if waited >= self.patience:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        import torch
        self.net.eval()
        with torch.no_grad():
            chance = torch.sigmoid(self.net(self._prepare(X)).squeeze(1)).numpy()
        return np.column_stack([1 - chance, chance])


def torch_available():
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def build_models(settings):
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "decision_tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=1),
        "random_forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=1),
        "gradient_boosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, min_samples_leaf=50,
                                                            l2_regularization=1.0, early_stopping=False, random_state=1),
        "isolation_forest": IsolationScorer(),
    }
    if torch_available():
        t = settings["model"]["torch"]
        models["pytorch_network"] = TorchNetwork(t["hidden"], t["epochs"], t["learning_rate"],
                                                 t["batch_size"], t["patience"], t["seed"])
    return models


def fit_model(name, model, X, y, X_valid, y_valid):
    if name == "pytorch_network":
        return model.fit(X, y, X_valid, y_valid)
    return model.fit(X, y)


def best_f1_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-9)
    return float(thresholds[int(np.argmax(f1))])
