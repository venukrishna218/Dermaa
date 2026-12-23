# Disease class labels mapped to index
SD198_CLASSES = {
    0: "Eczema (Atopic Dermatitis)",
    1: "Psoriasis Vulgaris",
    2: "Allergic Contact Dermatitis",
    3: "Tinea Corporis (Ringworm / Fungal)",
    4: "Basal Cell Carcinoma",
    5: "Malignant Melanoma",
    6: "Seborrheic Dermatitis",
    7: "Herpes Zoster (Shingles)",
    8: "Urticaria (Hives)",
    9: "Acne Vulgaris",
    10: "Lichen Planus",
    11: "Pityriasis Rosea",
    12: "Vitiligo",
    13: "Impetigo",
    14: "Scabies",
    15: "Actinic Keratosis"
}

def get_class_name(idx: int) -> str:
    return SD198_CLASSES.get(idx, f"Dermatosis Condition #{idx}")