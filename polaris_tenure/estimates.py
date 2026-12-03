# Copyright (c) 2026, UChicago Argonne, LLC
# BSD OPEN SOURCE LICENSE. Full license can be found in LICENSE.md
from __future__ import annotations

import numpy as np
import pandas as pd

from ._common import column, frames, indicator, normal_icdf, primary_driver, random_values
from .validation import validate_home, validate_job


def estimate_time_in_home(households, persons=None) -> pd.Series:
    households, persons = frames(households, persons)
    validate_home(households, persons)
    driver = primary_driver(households, persons)
    income = column(households, "Income").astype(float)
    age = column(driver, "Age").astype(float)
    apartment = 1.0 - indicator(column(households, "Housing_unit_type"), 1, "single_family")
    own_home = column(households, "Own_Home").astype(float)
    children = column(households, "Number_of_Children").astype(float)
    students = column(households, "Number_of_Students").astype(float)
    bx = (2.0124 + 1.0273 * own_home - 0.1264 * apartment - 0.0331 * income / 52000 - 0.0911 * children
          - 0.0878 * column(households, "Number_of_Females") + 0.0107 * 0.63 + 0.0172 * (1 - apartment)
          - 0.114 * 0.49 * (1 - own_home) + 0.2688 * np.maximum(students - children, 0)
          + 0.2243 * np.maximum(students - children, 0) + 0.1206 * indicator(column(driver, "Journey_To_Work_Mode"), 1, "automobile"))
    estimates = np.exp(bx + 1.3644 * normal_icdf(1.0 - random_values(len(households))))
    return pd.Series(np.clip(estimates, 0.1, age - 16), index=households.index, name="time_in_home")


def estimate_time_in_job(households, persons=None) -> pd.Series:
    _, persons = frames(households, persons)
    validate_job(persons)
    income = column(persons, "Income").astype(float)
    age = column(persons, "Age").astype(float)
    industry = column(persons, "Employment_Industry_Base")
    bx = (0.0096 + 0.8618 * income / 52000 + 0.5346 * column(persons, "Is_Fulltime_Worker")
          + 0.2982 * column(persons, "flexible_work") - 0.3614 * indicator(column(persons, "Telecommute_Frequency"), 5)
          - 0.0578 + 0.3634 * indicator(industry, 19) - 0.1326 * indicator(industry, 13)
          + 0.1785 * indicator(column(persons, "Gender"), 2) + 0.1178 * age / 10)
    estimates = np.exp(bx + 1.3205 * normal_icdf(1.0 - random_values(len(persons))))
    return pd.Series(np.clip(estimates, 0.1, age - 16), index=persons.index, name="time_in_job")
