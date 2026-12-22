"""Geographic utilities shared by evaluation and physical auditing."""

from __future__ import annotations

import math

EARTH_RADIUS_KM = 6371.0

BASIN_BOUNDS = {
    "NA": {"lat": (-5.0, 55.0), "lon": (260.0, 360.0)},
    "EP": {"lat": (-5.0, 60.0), "lon": (180.0, 290.0)},
    "WP": {"lat": (-5.0, 60.0), "lon": (100.0, 180.0)},
    "NI": {"lat": (0.0, 40.0), "lon": (40.0, 110.0)},
    "SI": {"lat": (-50.0, 5.0), "lon": (20.0, 150.0)},
    "SP": {"lat": (-50.0, 5.0), "lon": (135.0, 240.0)},
}


def normalize_lon_360(lon: float) -> float:
    return lon % 360.0


def signed_lon(lon: float) -> float:
    lon = normalize_lon_360(lon)
    return lon - 360.0 if lon > 180.0 else lon


def in_basin(lat: float, lon: float, basin: str) -> bool:
    bounds = BASIN_BOUNDS.get(basin)
    if not bounds:
        return True
    lat_min, lat_max = bounds["lat"]
    lon_min, lon_max = bounds["lon"]
    lon360 = normalize_lon_360(lon)
    return lat_min <= lat <= lat_max and lon_min <= lon360 <= lon_max


def validate_coordinates(lat: float, lon: float) -> tuple[float, float]:
    for value, low, high, name in ((lat, -90, 90, "latitude"), (lon, -180, 360, "longitude")):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f"Invalid {name}: {value!r}")
    return float(lat), float(lon)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lon1 = validate_coordinates(lat1, lon1)
    lat2, lon2 = validate_coordinates(lat2, lon2)
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(signed_lon(lon2) - signed_lon(lon1))
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lon1 = validate_coordinates(lat1, lon1)
    lat2, lon2 = validate_coordinates(lat2, lon2)
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlambda = math.radians(signed_lon(lon2) - signed_lon(lon1))
    y = math.sin(dlambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlambda)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def destination_point(lat: float, lon: float, bearing: float, distance_km: float) -> tuple[float, float]:
    """Project a point along a great-circle bearing by a distance in km."""

    angular_distance = distance_km / EARTH_RADIUS_KM
    phi1 = math.radians(lat)
    lambda1 = math.radians(signed_lon(lon))
    theta = math.radians(bearing)
    phi2 = math.asin(
        math.sin(phi1) * math.cos(angular_distance)
        + math.cos(phi1) * math.sin(angular_distance) * math.cos(theta)
    )
    lambda2 = lambda1 + math.atan2(
        math.sin(theta) * math.sin(angular_distance) * math.cos(phi1),
        math.cos(angular_distance) - math.sin(phi1) * math.sin(phi2),
    )
    return math.degrees(phi2), signed_lon(math.degrees(lambda2))


def project_point(lat: float, lon: float, dlat: float, dlon: float) -> tuple[float, float]:
    return lat + dlat, signed_lon(lon + dlon)
