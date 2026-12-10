"""Hierarki label untuk S4: setiap kelas PlantVillage = (tanaman, penyakit).

Nama kelas berbentuk "Tanaman___Penyakit". Kelas "Background_without_leaves" diberi tanaman "Background"
dan penyakit "no_leaf". Nama penyakit dipakai lintas tanaman, misalnya "Bacterial_spot" muncul di Peach,
Pepper, dan Tomato, dan "healthy" muncul di banyak tanaman.

Pakai:
    from label_hierarchy import LabelHierarchy
    hierarchy = LabelHierarchy()
    hierarchy.plant_of_class[class_index], hierarchy.disease_of_class[class_index]
"""
import numpy as np

from data import classes

BACKGROUND_CLASS = "Background_without_leaves"


def split_class_name(class_name):
    """'Tomato___Early_blight' -> ('Tomato', 'Early_blight')."""
    if class_name == BACKGROUND_CLASS:
        return "Background", "no_leaf"
    plant_name, disease_name = class_name.split("___")
    return plant_name, disease_name


class LabelHierarchy:
    def __init__(self, class_names=None):
        self.class_names = list(class_names) if class_names is not None else classes()
        pairs = [split_class_name(name) for name in self.class_names]
        self.plant_names = sorted({plant for plant, _ in pairs})
        self.disease_names = sorted({disease for _, disease in pairs})
        self.num_classes = len(self.class_names)
        self.num_plants = len(self.plant_names)
        self.num_diseases = len(self.disease_names)

        self.plant_of_class = np.array([self.plant_names.index(plant) for plant, _ in pairs])
        self.disease_of_class = np.array([self.disease_names.index(disease) for _, disease in pairs])

        # class_index_table[plant, disease] = indeks kelas, atau -1 kalau pasangan itu tidak ada di dataset
        self.class_index_table = np.full((self.num_plants, self.num_diseases), -1)
        self.class_index_table[self.plant_of_class, self.disease_of_class] = np.arange(self.num_classes)
        self.valid_pair_mask = self.class_index_table >= 0

        # plant_membership[plant, class] = 1 kalau kelas itu milik tanaman tersebut
        self.plant_membership = np.zeros((self.num_plants, self.num_classes), dtype=bool)
        self.plant_membership[self.plant_of_class, np.arange(self.num_classes)] = True

    def plant_labels(self, class_labels):
        return self.plant_of_class[np.asarray(class_labels)]

    def disease_labels(self, class_labels):
        return self.disease_of_class[np.asarray(class_labels)]

    def plant_probabilities(self, class_probabilities):
        """Jumlahkan probabilitas 39 kelas menjadi probabilitas per tanaman."""
        return np.asarray(class_probabilities) @ self.plant_membership.T.astype(np.float64)

    def disease_probabilities(self, class_probabilities):
        disease_membership = np.zeros((self.num_diseases, self.num_classes))
        disease_membership[self.disease_of_class, np.arange(self.num_classes)] = 1
        return np.asarray(class_probabilities) @ disease_membership.T

    def summary(self):
        return {"num_classes": self.num_classes, "num_plants": self.num_plants, "num_diseases": self.num_diseases,
                "plants": self.plant_names, "diseases": self.disease_names}


if __name__ == "__main__":  # cek mandiri: python src/label_hierarchy.py
    hierarchy = LabelHierarchy()
    assert hierarchy.valid_pair_mask.sum() == hierarchy.num_classes
    for index, name in enumerate(hierarchy.class_names):
        plant, disease = split_class_name(name)
        assert hierarchy.plant_names[hierarchy.plant_of_class[index]] == plant
        assert hierarchy.class_index_table[hierarchy.plant_of_class[index], hierarchy.disease_of_class[index]] == index
    print(hierarchy.summary())
