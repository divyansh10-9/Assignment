ENTITY_TYPES = ["CREDIT_CARD", "PHONE", "EMAIL", "PERSON_NAME", "DATE", "CITY", "LOCATION"]
LABEL_LIST = ["O"] + [f"B-{x}" for x in ENTITY_TYPES] + [f"I-{x}" for x in ENTITY_TYPES]
LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}

PII_TRUE = {"CREDIT_CARD", "PHONE", "EMAIL", "PERSON_NAME", "DATE"}
def is_pii_label(label: str) -> bool:
    if label == "O": return False
    return label.split("-")[-1] in PII_TRUE