"""Utility functions for xhydro."""

import datetime as dt
import warnings
from copy import deepcopy

import xarray as xr
import xclim as xc
from xscen.diagnostics import health_checks


__all__ = ["health_checks", "merge_attributes", "update_history", "variable_to_attributes", "xclim_variable_injector"]

from pathlib import Path

import yaml


with Path(Path(__file__).parent / "data" / "variables.yml").open() as f:
    xhydro_variables = yaml.safe_load(f)

COORDINATES = xhydro_variables["coordinates"]


def xclim_variable_injector(
    name: str,
    *,
    attrs: dict | None = None,
    overwrite: bool = False,
    is_streamflow: bool = False,
):
    """
    Inject a variable into xclim with the specified metadata.

    Parameters
    ----------
    name : str
        The name of the variable to inject.
    attrs : dict, optional
        A dictionary containing the variable attributes. Required, unless `is_streamflow` is True.
        See the Notes section for the accepted fields in the `attrs` dictionary.
    overwrite : bool, default False
        Whether to overwrite an existing variable with the same name.
        If `inherited` is True in the `attrs` dictionary, the variable will automatically be overridden.
    is_streamflow : bool, default False
        Whether the variable represents streamflow. If True, the `rivo` attributes from xclim will be used as the default metadata for the variable.

    Notes
    -----
    CF conventions: https://cfconventions.org/Data/cf-standard-names/current/build/cf-standard-name-table.html
    CMIP controlled vocabulary terms:

        - https://wcrp-cmip.org/cmip-model-and-experiment-documentation/
        - https://airtable.com/appYNLuWqAgzLbhSq/shrKcLEdssxb8Yvcp/tblL7dJkC3vl5zQLb

    The `xclim` variables:  https://github.com/Ouranosinc/xclim/blob/main/src/xclim/data/variables.yml

    The following fields are accepted in the `attrs` dictionary:

        - cmip6: Indicates whether the variable is part of the CMIP6 standard.
        - canonical_units: The units in which the variable is usually expressed.
        - cell_methods: Description of how the variable is aggregated over time.
        - description: A human-readable description of the variable.
        - dimensions: A pint-compatible string describing the kind of quantity (e.g., length, time, mass).
        - standard_name: CF standard name for the variable, if applicable.
        - compatible_standard_names: A list of CF standard names that are compatible with this variable.
        - long_name: A human-readable name for the variable.
        - data_flags: A list of dictionaries describing any flags (xclim.core.dataflags) associated with the variable.

    A 'inherited' field can be used to indicate that the variable should inherit its properties from xclim. In this case,
    the variable will automatically adopt the attributes defined in xclim for the corresponding variable name, except for
    any attributes explicitly provided in the `attrs` dictionary.
    """
    attrs = deepcopy(attrs) or {}

    if name in xc.core.VARIABLES and not any([overwrite, attrs.get("inherited", False)]):
        warnings.warn(
            f"Variable '{name}' already exists and will not be overwritten. Use `overwrite=True` or set `inherited=True` in `attrs` to replace it.",
            UserWarning,
            stacklevel=2,
        )
    else:
        if is_streamflow:
            inherited_attrs = deepcopy(xc.core.VARIABLES["rivo"])
            attrs = inherited_attrs | attrs
        elif attrs.get("inherited", False):
            inherited_attrs = deepcopy(xc.core.VARIABLES[name])
            attrs.pop("inherited")
            attrs = inherited_attrs | attrs

        # Ensure that required attributes are provided either through inheritance or explicitly
        if any(v is None for v in (attrs.get("canonical_units"), attrs.get("description"))):
            raise ValueError("Both `canonical_units` and `description` must be provided.")

        xc.core.VARIABLES[name] = attrs


def variable_to_attributes(
    name: str,
) -> dict:
    """
    Return the attributes dictionary for a given variable name.

    Parameters
    ----------
    name : str
        The name of the variable for which to retrieve attributes.

    Returns
    -------
    dict
        The attributes dictionary associated with the variable.
    """
    base_attrs = deepcopy(xc.core.VARIABLES.get(name, {}))
    base_attrs["units"] = base_attrs.pop("canonical_units")
    base_attrs = {k: v for k, v in base_attrs.items() if k not in ["cmip6", "dimensions", "compatible_standard_names", "data_flags"]}
    return base_attrs


def update_history(
    hist_str: str,
    *inputs_list: xr.DataArray | xr.Dataset,
    new_name: str | None = None,
    **inputs_kws: xr.DataArray | xr.Dataset,
) -> str:
    r"""
    Return a history string with the timestamped message and the combination of the history of all inputs.

    The new history entry is formatted as "[<timestamp>] <new_name>: <hist_str> - xhydro version: <xhydro.__version__>."

    Parameters
    ----------
    hist_str : str
        The string describing what has been done on the data.
    \*inputs_list : xr.DataArray or xr.Dataset
        The datasets or variables that were used to produce the new object.
        Inputs given that way will be prefixed by their "name" attribute if available.
    new_name : str, optional
        The name of the newly created variable or dataset to prefix hist_msg.
    \*\*inputs_kws : xr.DataArray or xr.Dataset
        Mapping from names to the datasets or variables that were used to produce the new object.
        Inputs given that way will be prefixes by the passed name.

    Returns
    -------
    str
        The combine history of all inputs starting with `hist_str`.
    """
    from xhydro import (  # pylint: disable=cyclic-import,import-outside-toplevel
        __version__,
    )

    merged_history = merge_attributes(
        "history",
        *inputs_list,
        new_line="\n",
        missing_str="",
        **inputs_kws,
    )
    if len(merged_history) > 0 and not merged_history.endswith("\n"):
        merged_history += "\n"
    merged_history += f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {new_name or ''}: {hist_str} - xhydro version: {__version__}"
    return merged_history


def merge_attributes(
    attribute: str,
    *inputs_list: xr.DataArray | xr.Dataset,
    new_line: str = "\n",
    missing_str: str | None = None,
    **inputs_kws: xr.DataArray | xr.Dataset,
) -> str:
    r"""
    Merge attributes from several DataArrays or Datasets.

    If more than one input is given, its name (if available) is prepended as: "<input name> : <input attribute>".

    Parameters
    ----------
    attribute : str
        The attribute to merge.
    \*inputs_list : xr.DataArray or xr.Dataset
        The datasets or variables that were used to produce the new object.
        Inputs given that way will be prefixed by their `name` attribute if available.
    new_line : str
        The character to put between each instance of the attributes. Usually, in CF-conventions,
        the history attributes uses '\\n' while cell_methods uses ' '.
    missing_str : str
        A string that is printed if an input doesn't have the attribute. Defaults to None, in which
        case the input is simply skipped.
    \*\*inputs_kws : xr.DataArray or xr.Dataset
        Mapping from names to the datasets or variables that were used to produce the new object.
        Inputs given that way will be prefixes by the passed name.

    Returns
    -------
    str
        The new attribute made from the combination of the ones from all the inputs.
    """
    inputs = [(getattr(in_ds, "name", None), in_ds) for in_ds in inputs_list]
    inputs += list(inputs_kws.items())

    merged_attr = ""
    for in_name, in_ds in inputs:
        if attribute in in_ds.attrs or missing_str is not None:
            if in_name is not None and len(inputs) > 1:
                merged_attr += f"{in_name}: "
            merged_attr += in_ds.attrs.get(attribute, "" if in_name is None else missing_str)
            merged_attr += new_line

    if len(new_line) > 0:
        return merged_attr[: -len(new_line)]  # Remove the last added new_line
    return merged_attr
