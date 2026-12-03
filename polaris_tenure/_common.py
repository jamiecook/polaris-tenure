# Copyright (c) 2026, UChicago Argonne, LLC
# BSD OPEN SOURCE LICENSE. Full license can be found in LICENSE.md
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd
from popdelta import Population

_NORMAL = NormalDist()
_EPSILON = np.finfo(float).eps


def frames(households: pd.DataFrame | Population, persons: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if isinstance(households, Population):
        if persons is not None:
            raise TypeError("persons must be omitted when households is a Population")
        return households.households, households.persons
    if persons is None:
        raise TypeError("persons is required when households is a DataFrame")
    return households, persons


def column(frame: pd.DataFrame, name: str) -> pd.Series:
    for candidate in (name, name.lower()):
        if candidate in frame:
            return frame[candidate]
    raise KeyError(f"Required column {name!r} is missing")


def indicator(values: pd.Series, *expected: object) -> pd.Series:
    return values.isin(expected).astype(float)


def primary_driver(households: pd.DataFrame, persons: pd.DataFrame) -> pd.DataFrame:
    if "household_id" not in households or "household_id" not in persons:
        if len(households) != len(persons):
            raise KeyError("household_id is required when dataframes have different lengths")
        return persons.set_axis(households.index)
    drivers = persons
    if "is_primary_driver" in persons:
        drivers = persons.loc[persons["is_primary_driver"].astype(bool)]
    drivers = drivers.drop_duplicates("household_id").set_index("household_id")
    missing = households.loc[~households["household_id"].isin(drivers.index), "household_id"]
    if not missing.empty:
        raise ValueError(f"No primary driver found for household IDs: {missing.tolist()}")
    return drivers.loc[households["household_id"]].set_axis(households.index)


def normal_icdf(values: np.ndarray) -> np.ndarray:
    return np.asarray([_NORMAL.inv_cdf(float(value)) for value in values])


def normal_cdf(values: pd.Series) -> pd.Series:
    return values.map(_NORMAL.cdf)


def random_values(size: int) -> np.ndarray:
    return np.clip(np.random.random(size), _EPSILON, 1.0 - _EPSILON)
