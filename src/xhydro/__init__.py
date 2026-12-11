"""Hydrological analysis library built with xarray."""

###################################################################################
# Apache Software License 2.0
#
# Copyright (c) 2024, Thomas-Charles Fortier Filion, Trevor James Smith, Gabriel Rondeau-Genesse
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
###################################################################################

# Load xHydro variables into xclim
from pathlib import Path

import yaml

from . import cc, gis, indicators, modelling, utils


with Path(Path(__file__).parent / "data" / "variables.yml").open() as f:
    xhydro_variables = yaml.safe_load(f)
for name, attributes in xhydro_variables["variables"].items():
    utils.xclim_variable_injector(name, attrs=attributes)

# Import top-level functions
# TODO: Decide which functions to import at the top level

__author__ = """Thomas-Charles Fortier Filion"""
__email__ = "tcff_hydro@outlook.com"
__version__ = "0.9.2-dev.1"
