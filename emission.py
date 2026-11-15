
import numpy as np
import geopandas as gpd
import pandas as pd


class EmissionModel:
    def __init__(self, sigma=10.0):
        """
        sigma: Expected GPS measurement error in meters.
        note - will average the distance beteween labelled points and road segments for sigma value
        """
        self.sigma = sigma

    def log_probability(self, distance):
        """
        Log emission probability based on GPS-to-road distance.
        P = (1 / (sqrt(2 * pi) * sigma)) * exp(-0.5 * (distance / sigma)^2)
        """
        return (
            -0.5 * (distance / self.sigma) ** 2
            - np.log(np.sqrt(2 * np.pi) * self.sigma)
        )

    def calculate(self, gps_point, road_geometry):
        """
        Calculate log emission probability.

        gps_point: Shapely Point
        road_geometry: Shapely LineString
        """
        distance = gps_point.distance(road_geometry)

        return self.log_probability(distance)
