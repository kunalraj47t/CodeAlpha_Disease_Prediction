"""UCI feature codes and fictional starting examples."""

TITLES = {"heart": "Heart disease", "diabetes": "Diabetes", "breast_cancer": "Breast cancer"}
SYMPTOMS = {
    "polyuria": "Frequent urination", "polydipsia": "Excessive thirst",
    "sudden_weight_loss": "Sudden weight loss", "weakness": "Weakness",
    "polyphagia": "Excessive hunger", "genital_thrush": "Genital thrush",
    "visual_blurring": "Blurred vision", "itching": "Itching",
    "irritability": "Irritability", "delayed_healing": "Slow healing",
    "partial_paresis": "Partial muscle weakness", "muscle_stiffness": "Muscle stiffness",
    "alopecia": "Hair loss", "obesity": "Obesity",
}
LABELS = {
    "age": "Age (years)", "sex": "Sex", "cp": "Chest pain type",
    "trestbps": "Resting BP (mm Hg)", "chol": "Cholesterol (mg/dL)",
    "fbs": "Fasting glucose > 120 mg/dL", "restecg": "Resting ECG",
    "thalach": "Max. heart rate (bpm)", "exang": "Exercise-induced angina",
    "oldpeak": "ST depression", "slope": "Peak ST slope",
    "ca": "Major vessels seen", "thal": "Thal test result", "gender": "Gender",
    **SYMPTOMS,
}
YES_NO = {0: "No", 1: "Yes"}
CHOICES = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic"},
    "fbs": YES_NO, "exang": YES_NO,
    "restecg": {0: "Normal", 1: "ST–T abnormality", 2: "Left ventricular hypertrophy"},
    "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "ca": {i: str(i) for i in range(4)},
    "thal": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
    "gender": {"Female": "Female", "Male": "Male"},
    **{key: {"No": "No", "Yes": "Yes"} for key in SYMPTOMS},
}
MEASURES = ("radius", "texture", "perimeter", "area", "smoothness", "compactness",
            "concavity", "concave_points", "symmetry", "fractal_dimension")
STATS = ("Mean", "Standard error", "Worst")

# These are constructed examples, not records from either saved data split.
EXAMPLES = {
    "heart": {"age": 54, "sex": 1, "cp": 3, "trestbps": 128, "chol": 225, "fbs": 0,
              "restecg": 0, "thalach": 155, "exang": 0, "oldpeak": 1.2, "slope": 2,
              "ca": 0, "thal": 3},
    "diabetes": {"age": 46, "gender": "Male",
                 **{k: "Yes" if k in ("polyuria", "weakness") else "No" for k in SYMPTOMS}},
    "breast_cancer": {},
}
for i, values in enumerate([
    [14.2, 19.3, 92.5, 628, .096, .108, .077, .048, .179, .061],
    [.334, 1.2, 2.51, 27.2, .006, .021, .027, .012, .019, .003],
    [16.1, 26.3, 106.5, 799, .134, .259, .271, .123, .296, .083],
], start=1):
    for measure, value in zip(MEASURES, values, strict=True):
        key = f"{measure}{i}"
        LABELS[key] = f"{measure.replace('_', ' ').capitalize()} ({STATS[i-1].lower()})"
        EXAMPLES["breast_cancer"][key] = float(value)
