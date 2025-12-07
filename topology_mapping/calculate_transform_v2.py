import numpy as np
import cv2
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load reference point data
ref_points = pd.read_csv('config/reference_points.csv')

print("=" * 70)
print("Calculate Transformation Matrix (Compare Multiple Methods)")
print("=" * 70)
print(f"\nUsing {len(ref_points)} reference cities:")
print(ref_points.to_string(index=False))

# Prepare source points (pixel coordinates) and destination points (lat/lon)
src_points = ref_points[['pixel_x', 'pixel_y']].values.astype(np.float32)
dst_points = ref_points[['longitude', 'latitude']].values.astype(np.float32)

def calculate_error(src, dst, transform_func):
    """Calculate transformation error"""
    total_error = 0
    errors = []
    for i in range(len(src)):
        calc = transform_func(src[i])
        true_lat, true_lon = dst[i][1], dst[i][0]
        calc_lat, calc_lon = calc[1], calc[0]

        # Haversine distance
        R = 6371
        dlat = np.radians(calc_lat - true_lat)
        dlon = np.radians(calc_lon - true_lon)
        a = np.sin(dlat/2)**2 + np.cos(np.radians(true_lat)) * np.cos(np.radians(calc_lat)) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        error_km = R * c
        total_error += error_km
        errors.append(error_km)
    return total_error / len(src), errors

print("\n" + "=" * 70)
print("Method 1: Standard Perspective Transform (findHomography)")
print("=" * 70)

H1, _ = cv2.findHomography(src_points, dst_points, 0)

def transform_h1(pixel):
    p = np.array([[[pixel[0], pixel[1]]]], dtype=np.float32)
    result = cv2.perspectiveTransform(p, H1)
    return [result[0][0][0], result[0][0][1]]

avg_err1, errors1 = calculate_error(src_points, dst_points, transform_h1)
print(f"Average error: {avg_err1:.2f} km")

print("\n" + "=" * 70)
print("Method 2: Affine Transform (6 parameters)")
print("=" * 70)

# Use least squares to fit all points
from scipy.optimize import least_squares

def affine_residuals(params, src, dst):
    """Affine transformation residuals"""
    a, b, c, d, e, f = params
    residuals = []
    for i in range(len(src)):
        x, y = src[i]
        pred_lon = a * x + b * y + c
        pred_lat = d * x + e * y + f
        residuals.append(pred_lon - dst[i][0])
        residuals.append(pred_lat - dst[i][1])
    return residuals

# Initial guess
params0 = [0, 0, 0, 0, 0, 40]
result = least_squares(affine_residuals, params0, args=(src_points, dst_points))
affine_params = result.x
a, b, c, d, e, f = affine_params

print(f"Affine params: a={a:.6f}, b={b:.6f}, c={c:.2f}")
print(f"               d={d:.6f}, e={e:.6f}, f={f:.2f}")

def transform_affine(pixel):
    x, y = pixel[0], pixel[1]
    lon = a * x + b * y + c
    lat = d * x + e * y + f
    return [lon, lat]

avg_err2, errors2 = calculate_error(src_points, dst_points, transform_affine)
print(f"Average error: {avg_err2:.2f} km")

print("\n" + "=" * 70)
print("Method 3: 2nd-degree Polynomial Transform (Higher Precision)")
print("=" * 70)

# Use 2nd-degree polynomial (x, y, x^2, xy, y^2) for fitting
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(src_points)

# Fit longitude and latitude separately
model_lon = LinearRegression()
model_lat = LinearRegression()

model_lon.fit(X_poly, dst_points[:, 0])
model_lat.fit(X_poly, dst_points[:, 1])

def transform_poly(pixel):
    p = np.array([[pixel[0], pixel[1]]])
    p_poly = poly.transform(p)
    lon = model_lon.predict(p_poly)[0]
    lat = model_lat.predict(p_poly)[0]
    return [lon, lat]

avg_err3, errors3 = calculate_error(src_points, dst_points, transform_poly)
print(f"Average error: {avg_err3:.2f} km")

# Select best method
methods = [
    ("Perspective Transform", avg_err1, errors1, H1, "perspective"),
    ("Affine Transform", avg_err2, errors2, affine_params, "affine"),
    ("2nd-degree Polynomial", avg_err3, errors3, (model_lon, model_lat, poly), "polynomial")
]

best_method = min(methods, key=lambda x: x[1])

print("\n" + "=" * 70)
print(f"Best Method: {best_method[0]} (Average Error: {best_method[1]:.2f} km)")
print("=" * 70)

# Display detailed errors
print(f"\n{'City':<15} {'Pixel Coords':<15} {'Actual Lat/Lon':<25} {'Calculated Lat/Lon':<25} {'Error(km)'}")
print("-" * 70)

if best_method[4] == "affine":
    transform_best = transform_affine
elif best_method[4] == "polynomial":
    transform_best = transform_poly
else:
    transform_best = transform_h1

for idx, (row, err) in enumerate(zip(ref_points.itertuples(), best_method[2])):
    calc = transform_best([row.pixel_x, row.pixel_y])
    calc_lon, calc_lat = calc[0], calc[1]
    print(f"{row.city:<15} ({row.pixel_x:3.0f},{row.pixel_y:3.0f})      "
          f"({row.latitude:7.4f},{row.longitude:8.4f})   "
          f"({calc_lat:7.4f},{calc_lon:8.4f})   "
          f"{err:6.2f}")

print("-" * 70)
print(f"Average error: {best_method[1]:.2f} km")

# Generate code
print("\n" + "=" * 70)
print("Select Method to Use:")
print("=" * 70)
print("1. Perspective Transform (simple but higher error)")
print("2. Affine Transform (good balance)")
print("3. 2nd-degree Polynomial (highest precision, recommended)")
print(f"\nRecommended: {best_method[0]}")

# Generate affine transform code
if best_method[4] == "affine":
    print("\nCopy the following code to coordinate_converter.py:")
    print("=" * 70)
    print(f"""
# Affine transformation parameters
AFFINE_PARAMS = {{
    'a': {a},
    'b': {b},
    'c': {c},
    'd': {d},
    'e': {e},
    'f': {f}
}}

def pixel_to_latlon(x, y):
    lon = AFFINE_PARAMS['a'] * x + AFFINE_PARAMS['b'] * y + AFFINE_PARAMS['c']
    lat = AFFINE_PARAMS['d'] * x + AFFINE_PARAMS['e'] * y + AFFINE_PARAMS['f']
    return float(lat), float(lon)
""")

# Generate polynomial code
if best_method[4] == "polynomial":
    print("\nCopy the following code to coordinate_converter.py:")
    print("=" * 70)

    # Save model coefficients
    print(f"""
# 2nd-degree polynomial transformation coefficients
# Model: lon/lat = c0 + c1*x + c2*y + c3*x^2 + c4*xy + c5*y^2

LON_COEFFS = {list(model_lon.coef_)}
LON_INTERCEPT = {model_lon.intercept_}

LAT_COEFFS = {list(model_lat.coef_)}
LAT_INTERCEPT = {model_lat.intercept_}

def pixel_to_latlon(x, y):
    # Features: [1, x, y, x^2, xy, y^2]
    features = [1, x, y, x*x, x*y, y*y]

    lon = LON_INTERCEPT
    lat = LAT_INTERCEPT

    for i, coef in enumerate(LON_COEFFS):
        lon += coef * features[i]

    for i, coef in enumerate(LAT_COEFFS):
        lat += coef * features[i]

    return float(lat), float(lon)
""")

print("\nDone!")
