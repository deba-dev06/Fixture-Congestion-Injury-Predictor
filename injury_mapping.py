import re

RULES = [
    ("Fitness/Rest", r"\bfitness\b|\brest\b|fatigue"),
    ("Illness", r"\bill\b|\bvirus\b|\bflu\b|influenza|\bcold\b|\bfever\b|infection|stomach|\bheart\b|skin disease"),
    ("Hamstring", r"hamstring"),
    ("Groin/Adductor", r"groin|adductor|pubalgia|inguinal"),
    ("Calf/Shin", r"\bcalf\b|\bshin\b"),
    ("Thigh", r"thigh|gluteal"),
    ("Achilles", r"achilles"),
    ("Ankle", r"ankle"),
    ("Knee", r"knee|cruciate|ligament|meniscus|kneecap|patellar"),
    ("Foot/Toe", r"\bfoot\b|\btoe\b|metatarsal|\bheel\b"),
    ("Hip", r"\bhip\b"),
    ("Back", r"\bback\b|lumbar|lumbago"),
    ("Head/Neck", r"\bhead\b|concussion|facial|\bnose\b|\bneck\b"),
    ("Upper limb", r"shoulder|\barm\b|\bhand\b|wrist|finger|thumb|collarbone"),
    ("Chest/Ribs", r"chest|\brib"),
    ("Knock/Contusion", r"knock|bruise|contusion|dead leg"),
    ("Muscle (unspecified)", r"muscle|muscular|strain|stiffness"),
    ("Fracture", r"broken|fracture"),
    ("Unspecified", r"unknown"),
]

COMPILED = [(name, re.compile(pattern, re.IGNORECASE)) for name, pattern in RULES]


def categorize(label):
    if label is None or str(label).strip() == "":
        return "Unspecified"
    text = str(label)
    for name, pattern in COMPILED:
        if pattern.search(text):
            return name
    return "Other"