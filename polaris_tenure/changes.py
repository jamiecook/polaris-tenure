# Copyright (c) 2026, UChicago Argonne, LLC
# BSD OPEN SOURCE LICENSE. Full license can be found in LICENSE.md
from __future__ import annotations

import numpy as np
import pandas as pd

from ._common import column, frames, indicator, normal_cdf, primary_driver
from .validation import validate_home, validate_job


def check_home_location_change(households, persons=None) -> pd.Series:
    households, persons = frames(households, persons)
    validate_home(households, persons, change=True)
    driver = primary_driver(households, persons)
    current = column(households, "time_in_home").astype(float)
    timeframe = column(households, "timeframe").astype(float)
    income = column(households, "Income").astype(float)
    apartment = 1.0 - indicator(column(households, "Housing_unit_type"), 1, "single_family")
    own_home = column(households, "Own_Home").astype(float)
    children = column(households, "Number_of_Children").astype(float)
    students = column(households, "Number_of_Students").astype(float)
    bx = (2.0124 + 1.0273 * own_home - 0.1264 * apartment - 0.0331 * income / 52000 - 0.0911 * children
          - 0.0878 * column(households, "Number_of_Females") + 0.0107 * 0.63 + 0.0172 * (1 - apartment)
          - 0.114 * 0.49 * (1 - own_home) + 0.492 * np.maximum(students - children, 0)
          + 0.1206 * indicator(column(driver, "Journey_To_Work_Mode"), 1, "automobile"))
    probability = 1 - (1 - normal_cdf((np.log(current + timeframe) - bx) / 1.3644)) / (1 - normal_cdf((np.log(current) - bx) / 1.3644))
    return pd.Series(np.random.random(len(households)) <= probability, index=households.index, name="home_location_change")


def check_work_location_change(households, persons=None) -> pd.Series:
    _, persons = frames(households, persons)
    validate_job(persons, change=True)
    current = column(persons, "time_in_job").astype(float)
    timeframe = column(persons, "timeframe").astype(float)
    income = column(persons, "Income").astype(float)
    age = column(persons, "Age").astype(float)
    industry = column(persons, "Employment_Industry_Base")
    bx = (0.0096 + 0.8618 * income / 52000 + 0.5346 * column(persons, "Is_Fulltime_Worker")
          + 0.2982 * column(persons, "flexible_work") - 0.3614 * indicator(column(persons, "Telecommute_Frequency"), 5)
          - 0.0578 + 0.3634 * indicator(industry, 19) - 0.1326 * indicator(industry, 13)
          + 0.1785 * indicator(column(persons, "Gender"), 2) + 0.1178 * age / 10)
    probability = 1 - (1 - normal_cdf((np.log(current + timeframe) - bx) / 1.3205)) / (1 - normal_cdf((np.log(current) - bx) / 1.3205))
    return pd.Series(np.random.random(len(persons)) <= probability, index=persons.index, name="work_location_change")
