"""Demonstration regions. Zone names/PIN centroids were carried over from the legacy SIE ``datagen``
(approximate neighbourhood centroids, used only to place SYNTHETIC demo orders)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Region:
    name: str
    min_lat: float
    max_lat: float
    min_lng: float
    max_lng: float
    depot: tuple[float, float]
    zones: tuple[tuple[str, str, float, float], ...]  # (pin, locality, lat, lng)

    def contains(self, lat: float, lng: float) -> bool:
        return self.min_lat <= lat <= self.max_lat and self.min_lng <= lng <= self.max_lng


HYDERABAD = Region(
    name="Hyderabad", min_lat=17.20, max_lat=17.70, min_lng=78.20, max_lng=78.70, depot=(17.4710, 78.4440),
    zones=(
        ("500084", "Kondapur", 17.4622, 78.3568), ("500032", "Gachibowli", 17.4401, 78.3489),
        ("500081", "Madhapur / Hitech City", 17.4483, 78.3915), ("500072", "Kukatpally", 17.4948, 78.3996),
        ("500016", "Ameerpet / Begumpet", 17.4375, 78.4482), ("500034", "Banjara Hills", 17.4156, 78.4347),
        ("500033", "Jubilee Hills", 17.4319, 78.4073), ("500003", "Secunderabad", 17.4399, 78.4983),
        ("500049", "Miyapur", 17.4968, 78.3614), ("500089", "Manikonda", 17.4050, 78.3866),
        ("500014", "Kompally", 17.5360, 78.4870), ("500039", "Uppal", 17.4058, 78.5591),
        ("500074", "LB Nagar", 17.3457, 78.5522), ("500060", "Dilsukhnagar", 17.3688, 78.5247),
        ("500037", "Balanagar", 17.4710, 78.4440),
    ),
)
BENGALURU = Region(
    name="Bengaluru", min_lat=12.70, max_lat=13.25, min_lng=77.40, max_lng=77.90, depot=(12.8166, 77.6950),
    zones=(
        ("560102", "HSR Layout", 12.9116, 77.6474), ("560034", "Koramangala", 12.9352, 77.6245),
        ("560066", "Whitefield", 12.9698, 77.7500), ("560038", "Indiranagar", 12.9784, 77.6408),
        ("560100", "Electronic City", 12.8452, 77.6602), ("560037", "Marathahalli", 12.9569, 77.7011),
        ("560076", "BTM Layout", 12.9166, 77.6101), ("560041", "Jayanagar", 12.9308, 77.5838),
        ("560078", "JP Nagar", 12.9063, 77.5857), ("560103", "Bellandur", 12.9304, 77.6784),
        ("560024", "Hebbal", 13.0358, 77.5970), ("560064", "Yelahanka", 13.1007, 77.5963),
        ("560003", "Malleshwaram", 13.0035, 77.5710), ("560070", "Banashankari", 12.9255, 77.5468),
        ("560099", "Bommasandra", 12.8166, 77.6950),
    ),
)
REGIONS = {"hyderabad": HYDERABAD, "bengaluru": BENGALURU}

# Time windows carried over from SIE (minutes since midnight, local time).
WINDOWS: dict[str, tuple[int, int]] = {"W1": (540, 720), "W2": (720, 900), "W3": (900, 1080), "W4": (1080, 1260)}
