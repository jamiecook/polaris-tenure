# Copyright (c) 2026, UChicago Argonne, LLC
# BSD OPEN SOURCE LICENSE. Full license can be found in LICENSE.md
from __future__ import annotations

import pandera.pandas as pa
import pandas as pd


def schema(columns: tuple[str, ...]) -> pa.DataFrameSchema:
    return pa.DataFrameSchema({column: pa.Column(object, required=True, nullable=True) for column in columns}, strict=False)


HOUSEHOLDS_SCHEMA = schema(("household_id", "Income", "Housing_unit_type", "Own_Home", "Number_of_Children", "Number_of_Females", "Number_of_Students"))
PERSONS_SCHEMA = schema(("household_id", "Age", "Journey_To_Work_Mode", "Income", "Gender", "Is_Fulltime_Worker", "Telecommute_Frequency", "Employment_Industry_Base", "flexible_work"))
HOME_CHANGE_SCHEMA = schema(("time_in_home", "timeframe"))
JOB_CHANGE_SCHEMA = schema(("time_in_job", "timeframe"))


def validate_home(households: pd.DataFrame, persons: pd.DataFrame, change: bool = False) -> None:
    HOUSEHOLDS_SCHEMA.validate(households)
    PERSONS_SCHEMA.validate(persons)
    if change:
        HOME_CHANGE_SCHEMA.validate(households)


def validate_job(persons: pd.DataFrame, change: bool = False) -> None:
    PERSONS_SCHEMA.validate(persons)
    if change:
        JOB_CHANGE_SCHEMA.validate(persons)
