"""Map iRacing paint directory names to human-readable car names.

iRacing names paint folders after its internal car directory (e.g. "porsche992rgt3").
Anything not in the table falls back to a prettified version of the folder name, so a
new car released next season still shows up sensibly instead of breaking the UI.
"""

import re

DISPLAY_NAMES = {
    "acuraarx06gtp": "Acura ARX-06 GTP",
    "acuransxevo22gt3": "Acura NSX Evo 22 GT3",
    "amvantageevogt3": "Aston Martin Vantage Evo GT3",
    "amvantagegt4": "Aston Martin Vantage GT4",
    "audi90gto": "Audi 90 GTO",
    "audir8lmsevo2gt3": "Audi R8 LMS Evo II GT3",
    "bmwlmdh": "BMW M Hybrid V8 LMDh",
    "bmwm2csr": "BMW M2 CS Racing",
    "bmwm2g87": "BMW M2 (G87)",
    "bmwm4evogt4": "BMW M4 Evo GT4",
    "bmwm4gt3": "BMW M4 GT3",
    "bmwm4gt4": "BMW M4 GT4",
    "c6r": "Chevrolet Corvette C6.R GT1",
    "c7vettedp": "Chevrolet Corvette C7 Daytona Prototype",
    "cadillacctsvr": "Cadillac CTS-V Racing",
    "cadillacvseriesrgtp": "Cadillac V-Series.R GTP",
    "chevyvettez06rgt3": "Chevrolet Corvette Z06 GT3.R",
    "crosscartn11": "Cross Car N11",
    "dallaraf3": "Dallara F3",
    "dallarail15": "Dallara IL-15",
    "dallarair18": "Dallara IR-18",
    "dallarap217": "Dallara P217 LMP2",
    "euronascar": "EuroNASCAR Car",
    "ferrari296gt3": "Ferrari 296 GT3",
    "ferrari488gte": "Ferrari 488 GTE",
    "ferrari499p": "Ferrari 499P",
    "fordgt2017": "Ford GT (2017)",
    "fordmustanggt3": "Ford Mustang GT3",
    "lamborghinievogt3": "Lamborghini Huracan Evo GT3",
    "ligierjsp320": "Ligier JS P320",
    "mclaren720sgt3": "McLaren 720S GT3 Evo",
    "mercedesamgevogt3": "Mercedes-AMG GT3 Evo",
    "porsche963gtp": "Porsche 963 GTP",
    "porsche992rgt3": "Porsche 911 GT3 R (992)",
}

# Coarse class tags, used for filtering in the UI.
CLASS_PATTERNS = [
    (r"gtp|lmdh|499p|hybrid", "GTP / Hypercar"),
    (r"lmp|p217|jsp3|dp$|dp\b", "Prototype"),
    (r"gt3", "GT3"),
    (r"gt4", "GT4"),
    (r"gte|gt1|gtlm", "GTE / GT1"),
    (r"dallarair18|dallaraf3|dallarail15|indy|formula|fr25|skippy", "Open Wheel"),
    (r"trucks|nascar|cup|xfinity|legends|latemodel", "Oval / Stock"),
    (r"^dirt", "Dirt"),
]


def display_name(car_dir: str) -> str:
    """Human-readable name for an iRacing paint directory."""
    key = car_dir.lower().strip()
    if key in DISPLAY_NAMES:
        return DISPLAY_NAMES[key]
    # Fall back: "trucks silverado2019" -> "Trucks Silverado2019"
    return " ".join(part.capitalize() for part in re.split(r"[\s_-]+", car_dir) if part)


def car_class(car_dir: str) -> str:
    """Coarse class bucket for a paint directory, or 'Other'."""
    key = car_dir.lower()
    for pattern, label in CLASS_PATTERNS:
        if re.search(pattern, key):
            return label
    return "Other"
