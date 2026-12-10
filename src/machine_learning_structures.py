"""Classifier ML untuk S4: tiga classifier terbaik S2 dan empat struktur klasifikasi di atas fitur beku."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PREDICTION_THREADS = 8


def make_classifier(name, seed):
    """Hyperparameter sama dengan S2 (notebooks/s2_features_ml.ipynb)."""
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1500,
                                                                  solver="lbfgs", random_state=seed))
    if name == "svm_rbf":
        return make_pipeline(StandardScaler(), SVC(C=3.0, kernel="rbf", probability=True, class_weight="balanced",
                                                   random_state=seed))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=400, max_features="sqrt", min_samples_leaf=1,
                                      class_weight="balanced_subsample", n_jobs=2, random_state=seed)
    raise ValueError(name)


CLASSIFIERS = ("logistic_regression", "svm_rbf", "random_forest")


def one_hot(indices, size):
    codes = np.zeros((len(indices), size), dtype=np.float32)
    codes[np.arange(len(indices)), indices] = 1
    return codes


def full_probabilities(classifier, features, num_outputs):
    """predict_proba yang selalu punya kolom untuk semua label (urut 0..num_outputs-1)."""
    probabilities = np.zeros((len(features), num_outputs))
    # rows are scored independently, so splitting them over threads gives identical numbers faster
    chunks = np.array_split(np.arange(len(features)), min(PREDICTION_THREADS, max(1, len(features) // 8)))
    with ThreadPoolExecutor(len(chunks)) as pool:
        parts = list(pool.map(lambda rows: classifier.predict_proba(features[rows]), chunks))
    probabilities[:, classifier.classes_] = np.concatenate(parts)
    return probabilities


class StructuredClassifier:
    """Gabungan classifier yang sudah dilatih untuk satu struktur, -> probabilitas 39 kelas."""

    def __init__(self, structure, hierarchy, fitted):
        self.structure, self.hierarchy, self.fitted = structure, hierarchy, fitted

    def predict_proba(self, features):
        h = self.hierarchy
        if self.structure == "flat":
            return full_probabilities(self.fitted["flat"], features, h.num_classes)
        plant = full_probabilities(self.fitted["plant"], features, h.num_plants)
        result = np.zeros((len(features), h.num_classes))
        if self.structure == "hierarchical":
            for plant_index in range(h.num_plants):
                members = np.where(h.plant_of_class == plant_index)[0]
                local = self.fitted.get(f"local_{plant_index}")
                within = (np.ones((len(features), 1)) if local is None
                          else full_probabilities(local, features, len(members)))
                result[:, members] = plant[:, [plant_index]] * within
        elif self.structure == "multi_task":
            disease = full_probabilities(self.fitted["disease"], features, h.num_diseases)
            result = plant[:, h.plant_of_class] * disease[:, h.disease_of_class]
        else:  # conditional
            def disease_given_plant(plant_index):
                given = np.hstack([features, np.repeat(one_hot([plant_index], h.num_plants), len(features), 0)])
                return full_probabilities(self.fitted["conditional_disease"], given, h.num_diseases)
            # one prediction per plant; scikit-learn releases the GIL here, so threads give the same numbers faster
            with ThreadPoolExecutor(h.num_plants) as pool:
                disease_per_plant = list(pool.map(disease_given_plant, range(h.num_plants)))
            for plant_index in range(h.num_plants):
                disease = disease_per_plant[plant_index] * h.valid_pair_mask[plant_index]
                disease /= np.clip(disease.sum(1, keepdims=True), 1e-12, None)
                members = np.where(h.plant_of_class == plant_index)[0]
                result[:, members] = plant[:, [plant_index]] * disease[:, h.disease_of_class[members]]
        return result / np.clip(result.sum(1, keepdims=True), 1e-12, None)
