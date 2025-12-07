import numpy as np
import cv2
import pandas as pd

# Load reference point data
ref_points = pd.read_csv('config/reference_points.csv')

print("=" * 70)
print("Calculate Perspective Transformation Matrix")
print("=" * 70)
print(f"\nUsing {len(ref_points)} reference cities:")
print(ref_points.to_string(index=False))

# Prepare source points (pixel coordinates) and destination points (lat/lon)
src_points = ref_points[['pixel_x', 'pixel_y']].values.astype(np.float32)
dst_points = ref_points[['longitude', 'latitude']].values.astype(np.float32)

print("\nSource points (pixel coordinates):")
print(src_points)
print("\nDestination points (lat/lon):")
print(dst_points)

# Calculate transformation matrix using RANSAC (robust, handles 7 points)
H, mask = cv2.findHomography(src_points, dst_points, cv2.RANSAC, 5.0)

print("\nCalculated perspective transformation matrix H:")
print(H)

# Verify accuracy
print("\n" + "=" * 70)
print("Verify Transformation Accuracy:")
print("=" * 70)
print(f"{'City':<15} {'Pixel Coords':<15} {'Actual Lat/Lon':<25} {'Calculated Lat/Lon':<25} {'Error(km)'}")
print("-" * 70)

total_error = 0
for idx, row in ref_points.iterrows():
    pixel = np.array([[[row['pixel_x'], row['pixel_y']]]], dtype=np.float32)
    result = cv2.perspectiveTransform(pixel, H)
    calc_lon, calc_lat = result[0][0]

    true_lat, true_lon = row['latitude'], row['longitude']

    # Calculate error (using Haversine formula)
    R = 6371  # Earth radius (km)
    dlat = np.radians(calc_lat - true_lat)
    dlon = np.radians(calc_lon - true_lon)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(true_lat)) * np.cos(np.radians(calc_lat)) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    error_km = R * c
    total_error += error_km

    print(f"{row['city']:<15} ({row['pixel_x']:3.0f},{row['pixel_y']:3.0f})      "
          f"({true_lat:7.4f},{true_lon:8.4f})   "
          f"({calc_lat:7.4f},{calc_lon:8.4f})   "
          f"{error_km:6.2f}")

avg_error = total_error / len(ref_points)
print("-" * 70)
print(f"Average error: {avg_error:.2f} km")
print(f"Total error: {total_error:.2f} km")

# Generate copy-paste ready Python code
print("\n" + "=" * 70)
print("Copy the following code to coordinate_converter.py:")
print("=" * 70)
print(f"""
H = np.array([
    [{H[0,0]:e}, {H[0,1]:e}, {H[0,2]:e}],
    [{H[1,0]:e}, {H[1,1]:e}, {H[1,2]:e}],
    [{H[2,0]:e}, {H[2,1]:e}, {H[2,2]:e}]
])
""")

print("\nDone!")
