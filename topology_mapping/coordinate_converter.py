import numpy as np

# 2nd-degree polynomial transformation coefficients (based on 7 reference cities, avg error: 8.15 km)
# Model: lon/lat = intercept + c1*x + c2*y + c3*x^2 + c4*xy + c5*y^2
# Reference cities: New York, Chicago, Seattle, Los Angeles, Miami, Denver, New Orleans

LON_COEFFS = [0.0, 0.15301138, 0.024991842, -2.558303e-06, -0.0001325073, 2.0352862e-05]
LON_INTERCEPT = -134.6348876953125

LAT_COEFFS = [0.0, 0.017457373, -0.04580559, -5.0281727e-05, 4.0838062e-05, -5.5754503e-05]
LAT_INTERCEPT = 49.828857421875

def pixel_to_latlon(x, y):
    """
    Convert pixel coordinates to latitude/longitude (using 2nd-degree polynomial transformation)

    Args:
        x: Pixel X coordinate (0-512)
        y: Pixel Y coordinate (0-512)

    Returns:
        (latitude, longitude): Geographic coordinates

    Accuracy:
        Average error ~8.15 km (validated against 7 reference cities)
    """
    # Features: [1, x, y, x^2, xy, y^2]
    features = [1, x, y, x*x, x*y, y*y]

    lon = LON_INTERCEPT
    lat = LAT_INTERCEPT

    for i, coef in enumerate(LON_COEFFS):
        lon += coef * features[i]

    for i, coef in enumerate(LAT_COEFFS):
        lat += coef * features[i]

    return float(lat), float(lon)


def batch_pixel_to_latlon(pixels):
    """
    Batch convert multiple pixel points

    Args:
        pixels: List of pixel coordinates, format [(x1,y1), (x2,y2), ...]

    Returns:
        coords: List of lat/lon coordinates, format [(lat1,lon1), (lat2,lon2), ...]
    """
    coords = []
    for x, y in pixels:
        lat, lon = pixel_to_latlon(x, y)
        coords.append((lat, lon))

    return coords


# Test code
if __name__ == "__main__":
    print("=" * 70)
    print("Coordinate Converter Test (2nd-degree Polynomial)")
    print("=" * 70)

    # Verify reference cities
    test_cities = [
        ("New York", 435, 186, 40.7143, -74.0060),
        ("Chicago", 326, 194, 41.8818, -87.6232),
        ("Seattle", 73, 69, 47.6080, -122.3352),
        ("Los Angeles", 66, 284, 34.0522, -118.2437),
        ("Miami", 420, 429, 25.7617, -80.1918),
        ("Denver", 188, 227, 39.7420, -104.9915),
        ("New Orleans", 316, 377, 29.9547, -90.0751),
    ]

    print("\nValidating reference cities (avg error should be ~8.15 km):")
    print(f"{'City':<15} {'Pixel':<12} {'Calculated':<25} {'Actual':<25} {'Error(km)'}")
    print("-" * 70)

    total_error = 0
    for name, x, y, true_lat, true_lon in test_cities:
        lat, lon = pixel_to_latlon(x, y)

        # Calculate error
        import math
        R = 6371
        dlat = math.radians(lat - true_lat)
        dlon = math.radians(lon - true_lon)
        a = math.sin(dlat/2)**2 + math.cos(math.radians(true_lat)) * math.cos(math.radians(lat)) * math.sin(dlon/2)**2
        c = 2 * math.asin(math.sqrt(a))
        error_km = R * c
        total_error += error_km

        print(f"{name:<15} ({x:3d},{y:3d})   "
              f"{lat:7.4f}°N, {-lon:7.4f}°W   "
              f"{true_lat:7.4f}°N, {-true_lon:7.4f}°W   "
              f"{error_km:6.2f}")

    avg_error = total_error / len(test_cities)
    print("-" * 70)
    print(f"Average error: {avg_error:.2f} km")

    print("\nTesting random points:")
    test_points = [(256, 256), (200, 150), (350, 300)]
    for x, y in test_points:
        lat, lon = pixel_to_latlon(x, y)
        print(f"({x:3d},{y:3d}) → {lat:7.4f}°N, {-lon:7.4f}°W")
