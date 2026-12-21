"""Circulation territories of prepared source labels, shared by scanner consumers.

Categorical labels and connectivity are discrete anatomical inputs. A spatial
lung mask never authorizes replacing systemic blood.
"""

import numpy as np

# Names, not collapsed left/right blood, determine circulation territory.
LUMENS = {
    "blood: aorta lumen": (0, "aorta"),
    "blood: IVC lumen": (1, "ivc"),
    "blood: SVC + right brachiocephalic vein lumen": (1, "svc"),
    "blood: pulmonary artery lumen": (2, "pulmonary_artery"),
    "blood: pulmonary vein lumen": (3, "pulmonary_vein"),
}

ATTACHMENTS = {
    "aorta": ("blood: aortic root lumen", "Native aortic root lumen"),
    "ivc": ("blood: RA cavity", "Native RA blood cavity"),
    "svc": ("blood: RA cavity", "Native RA blood cavity"),
    "pulmonary_artery": ("blood: pulmonary root lumen", "Native pulmonary root lumen"),
    "pulmonary_vein": ("blood: LA cavity", "Native LA blood cavity"),
}


def attachment_labels(names, territory):
    """Recognize both fixed source names and canonical prepared-model names."""
    candidates = ATTACHMENTS[territory]
    return [key for key, value in names.items() if any(value.startswith(n) for n in candidates)]


PULMONARY_BLOOD_CLASSES = {
    "blood: pulmonary artery lumen": 0,
    "blood: pulmonary vein lumen": 1,
}


def source_territory(labels, names, roles):
    """A spatial lung mask cannot authorize overwriting aorta or caval blood."""
    protected = [
        key
        for key, role in roles.items()
        if role in ("left_blood", "right_blood") and names[key] not in PULMONARY_BLOOD_CLASSES
    ]
    cls = np.full(len(labels), -1, dtype=np.int8)
    for key, name in names.items():
        if name in PULMONARY_BLOOD_CLASSES:
            cls[labels == key] = PULMONARY_BLOOD_CLASSES[name]
    return ~np.isin(labels, protected), cls
