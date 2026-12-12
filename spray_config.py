"""Canonical crop disease taxonomy, dataset mappings, and precision pesticide spray matrix."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SprayChannel:
    spray_id: int
    code: str
    title: str
    chemical: str
    active_ingredient: str
    base_dosage: str
    target_group: str
    color_hex: str
    bgr: tuple[int, int, int]
    serial_cmd: str


SPRAY_CHANNELS: dict[int, SprayChannel] = {
    0: SprayChannel(
        spray_id=0,
        code="NO SPRAY",
        title="No Spray (Healthy / Standby)",
        chemical="None — Valve Closed",
        active_ingredient="N/A",
        base_dosage="0 mL/L",
        target_group="Healthy Foliage / No Target",
        color_hex="#10B981",
        bgr=(129, 185, 16),
        serial_cmd="SPRAY:0\n",
    ),
    1: SprayChannel(
        spray_id=1,
        code="SPRAY 1",
        title="Broad-Spectrum Fungicide",
        chemical="Mancozeb 75% WP / Azoxystrobin",
        active_ingredient="Mancozeb / Chlorothalonil",
        base_dosage="2.5 g/L water",
        target_group="Blights, Leaf Spots, Scab, Black Rot, Mold",
        color_hex="#3B82F6",
        bgr=(246, 130, 59),
        serial_cmd="SPRAY:1\n",
    ),
    2: SprayChannel(
        spray_id=2,
        code="SPRAY 2",
        title="Copper Bactericide",
        chemical="Copper Hydroxide / Copper Oxychloride",
        active_ingredient="Fixed Copper (50% WP)",
        base_dosage="2.0 g/L water",
        target_group="Bacterial Leaf Spots",
        color_hex="#F59E0B",
        bgr=(11, 158, 245),
        serial_cmd="SPRAY:2\n",
    ),
    3: SprayChannel(
        spray_id=3,
        code="SPRAY 3",
        title="Sulfur / Triazole Fungicide",
        chemical="Wettable Sulfur / Myclobutanil",
        active_ingredient="Elemental Sulfur / Propiconazole",
        base_dosage="2.5 g/L water",
        target_group="Powdery Mildew & Rust Fungi",
        color_hex="#A855F7",
        bgr=(247, 85, 168),
        serial_cmd="SPRAY:3\n",
    ),
    4: SprayChannel(
        spray_id=4,
        code="SPRAY 4",
        title="Miticide & Vector Control",
        chemical="Abamectin / Cold-Pressed Neem Oil",
        active_ingredient="Abamectin 1.8% EC / Azadirachtin",
        base_dosage="1.5 mL/L water",
        target_group="Spider Mites & Virus Insect Vectors",
        color_hex="#EF4444",
        bgr=(68, 68, 239),
        serial_cmd="SPRAY:4\n",
    ),
}


@dataclass(frozen=True)
class DiseaseInfo:
    key: str
    crop: str
    disease: str
    pathogen: str
    spray_id: int
    advisory: str

    @property
    def display_name(self) -> str:
        return f"{self.crop} — {self.disease}"

    @property
    def is_healthy(self) -> bool:
        return self.spray_id == 0 and self.key != "Background___No_Leaf"

    @property
    def is_background(self) -> bool:
        return self.key == "Background___No_Leaf"


CLASS_INFO: dict[str, DiseaseInfo] = {
    "Background___No_Leaf": DiseaseInfo(
        key="Background___No_Leaf",
        crop="No Leaf",
        disease="Background / Non-Plant",
        pathogen="None",
        spray_id=0,
        advisory="No plant leaf detected (background/object/person). All spray nozzles remain locked OFF.",
    ),
    "Apple___Cedar_Rust": DiseaseInfo(
        key="Apple___Cedar_Rust",
        crop="Apple",
        disease="Cedar Apple Rust",
        pathogen="Fungal (Rust)",
        spray_id=3,
        advisory="Apply Spray 3 (Sulfur/Myclobutanil) on orange rust pustules; repeat in 7-10 days.",
    ),
    "Apple___Healthy": DiseaseInfo(
        key="Apple___Healthy",
        crop="Apple",
        disease="Healthy",
        pathogen="Healthy",
        spray_id=0,
        advisory="Healthy apple leaf detected. Keep spray valves closed to conserve chemical.",
    ),
    "Apple___Powdery_Mildew": DiseaseInfo(
        key="Apple___Powdery_Mildew",
        crop="Apple",
        disease="Powdery Mildew",
        pathogen="Fungal (Mildew)",
        spray_id=3,
        advisory="Apply Spray 3 (Wettable Sulfur / Triazole) evenly across white powdery coating.",
    ),
    "Apple___Scab": DiseaseInfo(
        key="Apple___Scab",
        crop="Apple",
        disease="Apple Scab",
        pathogen="Fungal",
        spray_id=1,
        advisory="Apply Spray 1 (Mancozeb / Captan) to halt scab lesion spread on foliage.",
    ),
    "Bell_Pepper___Bacterial_Spot": DiseaseInfo(
        key="Bell_Pepper___Bacterial_Spot",
        crop="Bell Pepper",
        disease="Bacterial Spot",
        pathogen="Bacterial",
        spray_id=2,
        advisory="Apply Spray 2 (Copper Bactericide). Standard fungicides do not treat bacteria.",
    ),
    "Bell_Pepper___Healthy": DiseaseInfo(
        key="Bell_Pepper___Healthy",
        crop="Bell Pepper",
        disease="Healthy",
        pathogen="Healthy",
        spray_id=0,
        advisory="Healthy bell pepper foliage. No pesticide application required.",
    ),
    "Corn___Gray_Leaf_Spot": DiseaseInfo(
        key="Corn___Gray_Leaf_Spot",
        crop="Corn",
        disease="Gray Leaf Spot",
        pathogen="Fungal",
        spray_id=1,
        advisory="Apply Spray 1 (Azoxystrobin / Mancozeb) targeting rectangular gray lesions.",
    ),
    "Corn___Leaf_Blight": DiseaseInfo(
        key="Corn___Leaf_Blight",
        crop="Corn",
        disease="Northern Leaf Blight",
        pathogen="Fungal",
        spray_id=1,
        advisory="Apply Spray 1 (Broad-Spectrum Fungicide) on cigar-shaped necrotic lesions.",
    ),
    "Corn___Rust": DiseaseInfo(
        key="Corn___Rust",
        crop="Corn",
        disease="Common Rust",
        pathogen="Fungal (Rust)",
        spray_id=3,
        advisory="Apply Spray 3 (Triazole / Sulfur Fungicide) to suppress rust spore spread.",
    ),
    "Grape___Black_Rot": DiseaseInfo(
        key="Grape___Black_Rot",
        crop="Grape",
        disease="Black Rot",
        pathogen="Fungal",
        spray_id=1,
        advisory="Apply Spray 1 (Mancozeb / Myclobutanil) immediately to protect developing clusters.",
    ),
    "Grape___Healthy": DiseaseInfo(
        key="Grape___Healthy",
        crop="Grape",
        disease="Healthy",
        pathogen="Healthy",
        spray_id=0,
        advisory="Healthy grape leaf. No spray needed.",
    ),
    "Other_Crops___Healthy": DiseaseInfo(
        key="Other_Crops___Healthy",
        crop="Crop Leaf",
        disease="Healthy",
        pathogen="Healthy",
        spray_id=0,
        advisory="Healthy crop foliage (Blueberry/Cherry/Peach/Raspberry/Soybean/Strawberry). No spray.",
    ),
    "Potato___Early_Blight": DiseaseInfo(
        key="Potato___Early_Blight",
        crop="Potato",
        disease="Early Blight",
        pathogen="Fungal",
        spray_id=1,
        advisory="Apply Spray 1 (Mancozeb / Chlorothalonil) on concentric bullseye leaf lesions.",
    ),
    "Potato___Healthy": DiseaseInfo(
        key="Potato___Healthy",
        crop="Potato",
        disease="Healthy",
        pathogen="Healthy",
        spray_id=0,
        advisory="Healthy potato leaf. Keep nozzles off.",
    ),
    "Potato___Late_Blight": DiseaseInfo(
        key="Potato___Late_Blight",
        crop="Potato",
        disease="Late Blight",
        pathogen="Oomycete (Fungal-like)",
        spray_id=1,
        advisory="URGENT: Apply Spray 1 (Mancozeb / Metalaxyl). Late blight spreads rapidly in humidity.",
    ),
    "Squash___Powdery_Mildew": DiseaseInfo(
        key="Squash___Powdery_Mildew",
        crop="Squash",
        disease="Powdery Mildew",
        pathogen="Fungal (Mildew)",
        spray_id=3,
        advisory="Apply Spray 3 (Wettable Sulfur / Potassium Bicarbonate) on upper and lower leaf surfaces.",
    ),
    "Tomato___Bacterial_Spot": DiseaseInfo(
        key="Tomato___Bacterial_Spot",
        crop="Tomato",
        disease="Bacterial Spot",
        pathogen="Bacterial",
        spray_id=2,
        advisory="Apply Spray 2 (Copper Hydroxide Bactericide); avoid overhead watering.",
    ),
    "Tomato___Early_Blight": DiseaseInfo(
        key="Tomato___Early_Blight",
        crop="Tomato",
        disease="Early Blight",
        pathogen="Fungal",
        spray_id=1,
        advisory="Apply Spray 1 (Mancozeb / Chlorothalonil) starting at lower foliage.",
    ),
    "Tomato___Healthy": DiseaseInfo(
        key="Tomato___Healthy",
        crop="Tomato",
        disease="Healthy",
        pathogen="Healthy",
        spray_id=0,
        advisory="Healthy tomato leaf detected. Precision valves remain closed.",
    ),
    "Tomato___Late_Blight": DiseaseInfo(
        key="Tomato___Late_Blight",
        crop="Tomato",
        disease="Late Blight",
        pathogen="Oomycete (Fungal-like)",
        spray_id=1,
        advisory="URGENT: Apply Spray 1 (Broad-Spectrum Fungicide) immediately to halt blight outbreak.",
    ),
    "Tomato___Leaf_Mold": DiseaseInfo(
        key="Tomato___Leaf_Mold",
        crop="Tomato",
        disease="Leaf Mold",
        pathogen="Fungal",
        spray_id=1,
        advisory="Apply Spray 1 (Fungicide) under leaf canopy and improve greenhouse airflow.",
    ),
    "Tomato___Mosaic_Virus": DiseaseInfo(
        key="Tomato___Mosaic_Virus",
        crop="Tomato",
        disease="Mosaic Virus",
        pathogen="Viral (Vector-Borne)",
        spray_id=4,
        advisory="Viral: No chemical cure. Apply Spray 4 for insect vector control & isolate affected plant.",
    ),
    "Tomato___Septoria_Leaf_Spot": DiseaseInfo(
        key="Tomato___Septoria_Leaf_Spot",
        crop="Tomato",
        disease="Septoria Leaf Spot",
        pathogen="Fungal",
        spray_id=1,
        advisory="Apply Spray 1 (Chlorothalonil / Mancozeb) on dark circular leaf spots.",
    ),
    "Tomato___Spider_Mites": DiseaseInfo(
        key="Tomato___Spider_Mites",
        crop="Tomato",
        disease="Two-Spotted Spider Mites",
        pathogen="Pest (Arachnid)",
        spray_id=4,
        advisory="Apply Spray 4 (Abamectin / Neem Oil Miticide) thoroughly to leaf undersides.",
    ),
    "Tomato___Target_Spot": DiseaseInfo(
        key="Tomato___Target_Spot",
        crop="Tomato",
        disease="Target Spot",
        pathogen="Fungal",
        spray_id=1,
        advisory="Apply Spray 1 (Azoxystrobin / Mancozeb) to control expanding target lesions.",
    ),
    "Tomato___Yellow_Leaf_Curl_Virus": DiseaseInfo(
        key="Tomato___Yellow_Leaf_Curl_Virus",
        crop="Tomato",
        disease="Yellow Leaf Curl Virus",
        pathogen="Viral (Whitefly Vector)",
        spray_id=4,
        advisory="Viral: Apply Spray 4 (Neem / Insecticide) to control whitefly vectors & prune severely curled shoots.",
    ),
}

CLASS_NAMES: list[str] = sorted(CLASS_INFO.keys())

# Mapping from each raw dataset folder name -> canonical class name
PLANTVILLAGE_MAP: dict[str, str] = {
    "Pepper__bell___Bacterial_spot": "Bell_Pepper___Bacterial_Spot",
    "Pepper__bell___healthy": "Bell_Pepper___Healthy",
    "Potato___Early_blight": "Potato___Early_Blight",
    "Potato___healthy": "Potato___Healthy",
    "Potato___Late_blight": "Potato___Late_Blight",
    "Tomato_Bacterial_spot": "Tomato___Bacterial_Spot",
    "Tomato_Early_blight": "Tomato___Early_Blight",
    "Tomato_healthy": "Tomato___Healthy",
    "Tomato_Late_blight": "Tomato___Late_Blight",
    "Tomato_Leaf_Mold": "Tomato___Leaf_Mold",
    "Tomato_Septoria_leaf_spot": "Tomato___Septoria_Leaf_Spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato___Spider_Mites",
    "Tomato__Target_Spot": "Tomato___Target_Spot",
    "Tomato__Tomato_mosaic_virus": "Tomato___Mosaic_Virus",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato___Yellow_Leaf_Curl_Virus",
}

PLANTDOC_MAP: dict[str, str] = {
    "Apple leaf": "Apple___Healthy",
    "Apple rust leaf": "Apple___Cedar_Rust",
    "Apple Scab Leaf": "Apple___Scab",
    "Bell_pepper leaf": "Bell_Pepper___Healthy",
    "Bell_pepper leaf spot": "Bell_Pepper___Bacterial_Spot",
    "Blueberry leaf": "Other_Crops___Healthy",
    "Cherry leaf": "Other_Crops___Healthy",
    "Corn Gray leaf spot": "Corn___Gray_Leaf_Spot",
    "Corn leaf blight": "Corn___Leaf_Blight",
    "Corn rust leaf": "Corn___Rust",
    "grape leaf": "Grape___Healthy",
    "grape leaf black rot": "Grape___Black_Rot",
    "Peach leaf": "Other_Crops___Healthy",
    "Potato leaf early blight": "Potato___Early_Blight",
    "Potato leaf late blight": "Potato___Late_Blight",
    "Raspberry leaf": "Other_Crops___Healthy",
    "Soyabean leaf": "Other_Crops___Healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_Mildew",
    "Strawberry leaf": "Other_Crops___Healthy",
    "Tomato Early blight leaf": "Tomato___Early_Blight",
    "Tomato leaf": "Tomato___Healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_Spot",
    "Tomato leaf late blight": "Tomato___Late_Blight",
    "Tomato leaf mosaic virus": "Tomato___Mosaic_Virus",
    "Tomato leaf yellow virus": "Tomato___Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato Septoria leaf spot": "Tomato___Septoria_Leaf_Spot",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_Mites",
}

TEST_DATASET_MAP: dict[str, str] = {
    "Healthy": "Apple___Healthy",
    "Powdery": "Apple___Powdery_Mildew",
    "Rust": "Apple___Cedar_Rust",
}


def severity_profile(spray_id: int, lesion_pct: float) -> tuple[str, str, float]:
    """Return (severity_label, rate_recommendation, dose_multiplier) for variable-rate spraying."""
    if spray_id == 0:
        return "Healthy", "No Spray (0%)", 0.0
    if lesion_pct < 12.0:
        return "Mild", "Light Precision Mist (0.7x pulse)", 0.7
    if lesion_pct < 32.0:
        return "Moderate", "Standard Targeted Spray (1.0x pulse)", 1.0
    return "Severe", "Intensive Spot Treatment (1.3x pulse)", 1.3


def load_custom_spray_channels(preset_path) -> dict[int, SprayChannel]:
    """Overlay user-customized chemical names & dosages from JSON onto defaults."""
    import json
    from pathlib import Path

    channels = dict(SPRAY_CHANNELS)
    p = Path(preset_path)
    if not p.exists():
        return channels
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        for k_str, vals in raw.items():
            sid = int(k_str)
            if sid in channels and sid > 0:
                base = channels[sid]
                channels[sid] = SprayChannel(
                    spray_id=base.spray_id,
                    code=base.code,
                    title=vals.get("title", base.title),
                    chemical=vals.get("chemical", base.chemical),
                    active_ingredient=vals.get("active_ingredient", base.active_ingredient),
                    base_dosage=vals.get("base_dosage", base.base_dosage),
                    target_group=vals.get("target_group", base.target_group),
                    color_hex=base.color_hex,
                    bgr=base.bgr,
                    serial_cmd=base.serial_cmd,
                )
    except Exception:
        pass
    return channels


def save_custom_spray_channels(channels: dict[int, SprayChannel], preset_path) -> None:
    import json
    from pathlib import Path

    data = {
        str(sid): {
            "title": ch.title,
            "chemical": ch.chemical,
            "active_ingredient": ch.active_ingredient,
            "base_dosage": ch.base_dosage,
            "target_group": ch.target_group,
        }
        for sid, ch in channels.items()
        if sid > 0
    }
    Path(preset_path).write_text(json.dumps(data, indent=2), encoding="utf-8")

