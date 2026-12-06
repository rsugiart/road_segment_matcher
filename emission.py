
import numpy as np
import geopandas as gpd
import pandas as pd

W_DISTANCE = 1.0
W_HEADING = 2.0

class EmissionModel:
    def __init__(self, sigma=10.0, sigma_heading =30, directed = False, w_distance = W_DISTANCE, w_heading=W_HEADING):
        """
        sigma: Expected GPS measurement error in meters.
        note - will average the distance beteween labelled points and road segments for sigma value
        """
        self.sigma = sigma
        self.sigma_heading = sigma_heading #
        self.directed = directed
        self.w_distance = w_distance
        self.w_heading = w_heading

    #thsi is the probability P(distance|segment)
    def log_probability(self, distance):
        """
        Log emission probability based on GPS-to-road distance.
        P = (1 / (sqrt(2 * pi) * sigma)) * exp(-0.5 * (distance / sigma)^2)
        """
        distance = np.asarray(distance, dtype=float)
        return (
            -0.5 * (distance / self.sigma) ** 2
            - np.log(np.sqrt(2 * np.pi) * self.sigma)
        )

    #this is the probability P(heading|segment)
    def angle_diff(self, point_heading, seg_heading):
        d = np.abs(np.asarray(point_heading) - np.asarray(seg_heading)) %360.0
        d = np.where(d>180, 360-d,d)
        return d if self.directed else np.minimum(d, 180-d)

    def log_probability_heading(self, point_heading, seg_heading):
        #the uniform takes care of the case where the heading NaN (no recently scanned points)
        diff = self.angle_diff(point_heading, seg_heading)
        log_prob = (
            -0.5 * (diff / self.sigma_heading) ** 2
            - np.log(np.sqrt(2 * np.pi) * self.sigma_heading)
        )
        uniform_log_prob = -np.log(180 if self.directed else 90)  # Uniform distribution over 360 degrees
        return np.where(np.isnan(diff), uniform_log_prob, log_prob)

    #multiply the two probabilities P(distance|segment) * P(heading|segment)
    def log_probability_total(self, distance, point_heading, seg_heading):
        return(
            self.w_distance * self.log_probability(distance)
            + self.w_heading * self.log_probability_heading(point_heading, seg_heading)
        )
    
    def calculate(self, gps_point, road_geometry, point_heading=np.nan):
        """
        Calculate log emission probability.

        gps_point: Shapely Point
        road_geometry: Shapely LineString
        point_heading: float, optional
        """
        distance = gps_point.distance(road_geometry)
        if np.isnan(point_heading):
            return self.log_probability_total(distance,np.nan, np.nan)

        #calculate the heading of the nearest raod segment
        pos = road_geometry.project(gps_point)
        a = road_geometry.interpolate(max(pos - 2.0, 0.0))
        b = road_geometry.interpolate(min(pos + 2.0, road_geometry.length))
        seg_heading = (np.degrees(np.arctan2(b.x - a.x, b.y - a.y)) + 360.0) % 360.0
        return self.log_probability_total(distance, point_heading, seg_heading) 