"""Names and source files of supported feature-compression recipes."""

from pathlib import Path

TEMPLATES = Path(__file__).resolve().parents[1] / "config/release/feature_compression/512x512/fool"
SVBI = ("SVBI-S", "SVBI-M", "SVBI-L")
# XL 0.156 is a byte-for-byte copy of the 0.164 recipe. Run the latter once.
ABLATIONS = {
    f"{family}-{rate}": TEMPLATES / "ablations" / family / f"n=5_l={rate}{suffix}.yaml"
    for family, rates, suffix in (
        ("fool_m", ("0.156", "0.158", "0.160", "0.162", "0.164"), ""),
        ("fool_l", ("0.128", "0.142", "0.156", "0.164"), "_t=128"),
        ("fool_xl", ("0.160", "0.164"), "_t=128"),
    )
    for rate in rates
}
# Five-frame kernels, channel width, hyperprior width and epochs from the lambda 0.156 runs.
FIVE_FRAME = {"t5-24": (24, 32, 15), "t5-36": (36, 36, 10), "t5-48": (48, 48, 15)}
RECIPES = ("FOOL-S", "FOOL-M", "FOOL-L", "FOOL-XL", *SVBI, *ABLATIONS, *FIVE_FRAME, "restore-encoder")
RATE_DATASETS = {"xview": "xview", "spacenet3": "spacenet-3"}
