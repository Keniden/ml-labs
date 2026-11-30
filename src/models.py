"""Учебные реализации на NumPy. sklearn используется только для интерфейса.

Деревья ищут разбиения по ограниченной сетке квантилей (max_bins),
поэтому численно не обязаны повторять точный CART из sklearn.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class KNNBase(BaseEstimator):
    def __init__(self, n_neighbors=5, weights="uniform", p=2, batch_size=128):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p
        self.batch_size = batch_size

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y)
        self.n_features_in_ = self.X_.shape[1]
        if not 1 <= self.n_neighbors <= len(y):
            raise ValueError("Некорректное число соседей")
        if self.p not in (1, 2) or self.weights not in ("uniform", "distance"):
            raise ValueError("Поддерживаются p=1/2 и uniform/distance")
        if isinstance(self, ClassifierMixin):
            self.classes_, self.y_ = np.unique(y, return_inverse=True)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        result = []
        for start in range(0, len(X), self.batch_size):
            q = X[start:start + self.batch_size]
            if self.p == 2:
                d = np.sqrt(np.maximum((q*q).sum(1)[:, None] +
                            (self.X_*self.X_).sum(1)[None, :] - 2*q@self.X_.T, 0))
            else:
                d = np.zeros((len(q), len(self.X_)))
                for j in range(q.shape[1]):
                    d += np.abs(q[:, j, None] - self.X_[None, :, j])
            # Stable sorting resolves equal distances by training row order.
            idx = np.argsort(d, axis=1, kind="stable")[:, :self.n_neighbors]
            ds = np.take_along_axis(d, idx, axis=1)
            w = np.ones_like(ds)
            if self.weights == "distance":
                zero = ds <= 1e-12
                w = 1 / np.maximum(ds, 1e-12)
                w = np.where(zero.any(1)[:, None], zero.astype(float), w)
            if isinstance(self, ClassifierMixin):
                votes = np.stack([(w*(self.y_[idx] == k)).sum(1)
                                  for k in range(len(self.classes_))], axis=1)
                result.extend(self.classes_[votes.argmax(1)])
            else:
                result.extend((w*self.y_[idx]).sum(1)/w.sum(1))
        return np.asarray(result)


class OwnKNNClassifier(ClassifierMixin, KNNBase):
    pass


class OwnKNNRegressor(RegressorMixin, KNNBase):
    pass


class OwnLinearRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, alpha=0.0):
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, float)
        A = np.column_stack([np.ones(len(X)), X])
        penalty = np.eye(A.shape[1])*self.alpha
        penalty[0, 0] = 0
        self.coef_ = np.linalg.pinv(A.T@A + penalty)@A.T@np.asarray(y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return np.column_stack([np.ones(len(X)), X])@self.coef_


class OwnLogisticClassifier(ClassifierMixin, BaseEstimator):
    """Многоклассовая softmax-регрессия, градиентный спуск с backtracking."""
    def __init__(self, C=1.0, max_iter=1200, tol=1e-7):
        self.C = C
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X = np.asarray(X, float)
        A = np.column_stack([np.ones(len(X)), X])
        self.classes_, labels = np.unique(y, return_inverse=True)
        Y = np.eye(len(self.classes_))[labels]
        W = np.zeros((A.shape[1], Y.shape[1]))
        lam = 1/(len(X)*self.C)

        def loss_grad(W):
            Z = A@W
            Z -= Z.max(1, keepdims=True)
            exp = np.exp(Z)
            P = exp/exp.sum(1, keepdims=True)
            loss = -np.mean(np.log(np.maximum(P[np.arange(len(X)), labels], 1e-300)))
            loss += lam/2*(W[1:]**2).sum()
            g = A.T@(P-Y)/len(X)
            g[1:] += lam*W[1:]
            return loss, g

        rate = 1.0
        for step in range(self.max_iter):
            loss, grad = loss_grad(W)
            for _ in range(30):
                candidate = W-rate*grad
                next_loss, _ = loss_grad(candidate)
                if next_loss <= loss - 1e-4*rate*(grad*grad).sum():
                    break
                rate *= .5
            W = candidate
            if abs(loss-next_loss) < self.tol:
                break
            rate = min(rate*1.1, 10)
        self.coef_ = W
        self.n_iter_ = step+1
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        Z = np.column_stack([np.ones(len(X)), X])@self.coef_
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        return P/P.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class TreeBase(BaseEstimator):
    def __init__(self, max_depth=8, min_samples_leaf=2, max_features=None,
                 max_bins=24, random_state=42):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_bins = max_bins
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        self.n_features_in_ = X.shape[1]
        self.rng_ = np.random.default_rng(self.random_state)
        self.is_class_ = isinstance(self, ClassifierMixin)
        if self.is_class_:
            self.classes_, y = np.unique(y, return_inverse=True)
            target = np.eye(len(self.classes_))[y]
        else:
            target = y[:, None].astype(float)

        def build(ids, depth):
            T = target[ids]
            value = T.mean(0)
            node = {"value": value}
            if depth >= self.max_depth or len(ids) < 2*self.min_samples_leaf:
                return node
            parent = ((T-value)**2).sum()
            if parent < 1e-12:
                return node
            count = self.n_features_in_
            if self.max_features == "sqrt":
                count = max(1, int(np.sqrt(count)))
            elif isinstance(self.max_features, float):
                count = max(1, int(count*self.max_features))
            features = self.rng_.choice(self.n_features_in_, count, replace=False)
            best = parent
            split = None
            for j in features:
                vals = X[ids, j]
                thresholds = np.unique(np.quantile(vals, np.linspace(0, 1, self.max_bins+2)[1:-1]))
                mask = vals[:, None] <= thresholds
                nl = mask.sum(0)
                nr = len(ids)-nl
                valid = (nl >= self.min_samples_leaf) & (nr >= self.min_samples_leaf)
                if not valid.any():
                    continue
                sums = mask.T.astype(float)@T
                total = T.sum(0)
                # SSE for regression; n*Gini for one-hot classification.
                gain = (sums*sums).sum(1)/np.maximum(nl, 1)
                gain += ((total-sums)**2).sum(1)/np.maximum(nr, 1)
                scores = (T*T).sum()-gain
                scores[~valid] = np.inf
                k = int(scores.argmin())
                if scores[k] < best-1e-10:
                    best = scores[k]
                    split = (j, thresholds[k], mask[:, k])
            if split is not None:
                j, threshold, mask = split
                node.update(feature=j, threshold=float(threshold),
                            left=build(ids[mask], depth+1), right=build(ids[~mask], depth+1))
            return node
        self.root_ = build(np.arange(len(X)), 0)
        return self

    def _values(self, X):
        out = []
        for row in np.asarray(X, float):
            node = self.root_
            while "feature" in node:
                node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
            out.append(node["value"])
        return np.asarray(out)

    def predict(self, X):
        values = self._values(X)
        return self.classes_[values.argmax(1)] if self.is_class_ else values[:, 0]


class OwnTreeClassifier(ClassifierMixin, TreeBase):
    def predict_proba(self, X):
        return self._values(X)


class OwnTreeRegressor(RegressorMixin, TreeBase):
    pass


class ForestBase(BaseEstimator):
    def __init__(self, n_estimators=20, max_depth=8, min_samples_leaf=2,
                 max_features="sqrt", random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.n_features_in_ = X.shape[1]
        self.is_class_ = isinstance(self, ClassifierMixin)
        if self.is_class_:
            self.classes_ = np.unique(y)
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        for _ in range(self.n_estimators):
            ids = rng.integers(len(X), size=len(X))
            cls = OwnTreeClassifier if self.is_class_ else OwnTreeRegressor
            tree = cls(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                       max_features=self.max_features, random_state=int(rng.integers(2**31)))
            self.trees_.append(tree.fit(X[ids], y[ids]))
        return self

    def predict_proba(self, X):
        out = np.zeros((len(X), len(self.classes_)))
        for tree in self.trees_:
            positions = np.searchsorted(self.classes_, tree.classes_)
            out[:, positions] += tree.predict_proba(X)
        return out/len(self.trees_)

    def predict(self, X):
        if self.is_class_:
            return self.classes_[self.predict_proba(X).argmax(1)]
        return np.mean([t.predict(X) for t in self.trees_], axis=0)


class OwnForestClassifier(ClassifierMixin, ForestBase):
    pass


class OwnForestRegressor(RegressorMixin, ForestBase):
    pass


class BoostBase(BaseEstimator):
    def __init__(self, n_estimators=25, learning_rate=.1, max_depth=2,
                 min_samples_leaf=3, random_state=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    @staticmethod
    def _softmax(z):
        exp = np.exp(z-z.max(1, keepdims=True))
        return exp/exp.sum(1, keepdims=True)

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.n_features_in_ = X.shape[1]
        self.is_class_ = isinstance(self, ClassifierMixin)
        if self.is_class_:
            self.classes_, labels = np.unique(y, return_inverse=True)
            target = np.eye(len(self.classes_))[labels]
            self.initial_ = np.log(np.maximum(target.mean(0), 1e-12))
        else:
            target = y[:, None]
            self.initial_ = target.mean(0)
        pred = np.tile(self.initial_, (len(X), 1))
        self.stages_ = []
        for stage in range(self.n_estimators):
            residual = target - (self._softmax(pred) if self.is_class_ else pred)
            trees = []
            for k in range(target.shape[1]):
                tree = OwnTreeRegressor(max_depth=self.max_depth,
                                        min_samples_leaf=self.min_samples_leaf,
                                        random_state=self.random_state+stage)
                tree.fit(X, residual[:, k])
                pred[:, k] += self.learning_rate*tree.predict(X)
                trees.append(tree)
            self.stages_.append(trees)
        return self

    def _raw(self, X):
        pred = np.tile(self.initial_, (len(X), 1))
        for trees in self.stages_:
            pred += self.learning_rate*np.column_stack([t.predict(X) for t in trees])
        return pred

    def predict_proba(self, X):
        return self._softmax(self._raw(X))

    def predict(self, X):
        pred = self._raw(X)
        return self.classes_[pred.argmax(1)] if self.is_class_ else pred[:, 0]


class OwnBoostClassifier(ClassifierMixin, BoostBase):
    """First-order gradient boosting of softmax cross-entropy (без Newton шага)."""


class OwnBoostRegressor(RegressorMixin, BoostBase):
    """Градиентный бустинг для половины квадрата ошибки."""
