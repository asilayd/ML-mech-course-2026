import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform


N_BUOYS = 16
X_COLUMNS = [f"X{i}" for i in range(1, N_BUOYS + 1)]
Y_COLUMNS = [f"Y{i}" for i in range(1, N_BUOYS + 1)]
DISTANCE_COLUMNS = ["min_nn_dist", "mean_nn_dist", "mean_pair_dist"]


def _get_coordinates(df: pd.DataFrame) -> np.ndarray:
    """Собрать координаты в массив формы (число ферм, 16, 2)."""
    x = df[X_COLUMNS].to_numpy(dtype=float)
    y = df[Y_COLUMNS].to_numpy(dtype=float)
    return np.stack((x, y), axis=-1)


def _distance_statistics(
    coordinates: np.ndarray, index: pd.Index
) -> pd.DataFrame:
    results = []

    for row_coord in coordinates:
        pair_distances = pdist(row_coord)

        distance_matrix = squareform(pair_distances)
        np.fill_diagonal(distance_matrix, np.inf)
        nearest_distances = distance_matrix.min(axis=1)

        results.append((
            nearest_distances.min(),
            nearest_distances.mean(),
            pair_distances.mean(),
            pair_distances.std(ddof=0),
        ))

    return pd.DataFrame(
        results,
        index=index,
        columns=[*DISTANCE_COLUMNS, "std_pair_dist"],
    )


def build_distance_features(df: pd.DataFrame) -> pd.DataFrame:
    """Вернуть три исходных признака расстояний."""
    features = _distance_statistics(_get_coordinates(df), df.index)
    return features[DISTANCE_COLUMNS]


def build_geometry_features(df: pd.DataFrame) -> pd.DataFrame:
    """Вернуть восемь геометрических признаков с исходным индексом."""
    coordinates = _get_coordinates(df)
    features = _distance_statistics(coordinates, df.index)

    # Размах координат по X и Y для каждой конфигурации.
    width, height = np.ptp(coordinates, axis=1).T
    aspect_ratio = np.divide(
        width, height, out=np.full_like(width, np.nan), where=height != 0
    )

    # Сумма дисперсий по X и Y равна среднему квадрату расстояния до центра.
    spatial_variance = coordinates.var(axis=1, ddof=0).sum(axis=1)

    return features.assign(
        spatial_variance=spatial_variance,
        farm_width=width,
        farm_height=height,
        aspect_ratio=aspect_ratio,
    )

def build_buoy_features(df: pd.DataFrame) -> pd.DataFrame:
    """Вернуть по одной строке геометрических признаков на буй."""
    n_buoys = 16
    x_cols = [f"X{i}" for i in range(1, n_buoys + 1)]
    y_cols = [f"Y{i}" for i in range(1, n_buoys + 1)]
    x = df[x_cols].to_numpy(dtype=float)
    y = df[y_cols].to_numpy(dtype=float)

    nearest = np.empty_like(x)
    mean_dist = np.empty_like(x)
    diagonal = np.arange(n_buoys)

    for start in range(0, len(df), 4096):
        rows = slice(start, start + 4096)
        xb, yb = x[rows], y[rows]
        distances = np.hypot(
            xb[:, :, None] - xb[:, None, :],
            yb[:, :, None] - yb[:, None, :],
        )

        # На диагонали нули. Делим на число остальных буёв.
        mean_dist[rows] = distances.sum(axis=2) / (n_buoys - 1)

        # Исключаем расстояние от буя до самого себя при поиске минимума.
        distances[:, diagonal, diagonal] = np.inf
        nearest[rows] = distances.min(axis=2)

    return pd.DataFrame({
        "layout_id": np.repeat(np.arange(len(df)), n_buoys),
        "buoy_id": np.tile(np.arange(1, n_buoys + 1), len(df)),
        "x": x.ravel(),
        "y": y.ravel(),
        "buoy_nn_dist": nearest.ravel(),
        "buoy_mean_dist": mean_dist.ravel(),
    })