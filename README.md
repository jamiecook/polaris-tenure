# POLARIS Tenure Models

A small pip-installable package containing the POLARIS household transaction tenure models extracted from the C++ activity simulator.

## Install

```bash
pip install .
```

## API

```python
from polaris_tenure import (
    check_home_location_change,
    check_work_location_change,
    estimate_time_in_home,
    estimate_time_in_job,
)
```

Each function accepts either `(households, persons)` pandas DataFrames or a `popdelta.Population` as the first argument. Input columns are validated with Pandera before model execution.
