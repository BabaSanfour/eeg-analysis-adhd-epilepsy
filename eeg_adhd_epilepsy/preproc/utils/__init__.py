"""Preprocessing utility helpers.

Re-exports all public names so existing ``from .utils import ...`` calls in
the pipeline modules continue to work without changes.  New code is encouraged
to import from the specific submodule directly, e.g.::

    from eeg_adhd_epilepsy.preproc.utils.subjects import select_subjects
"""

from eeg_adhd_epilepsy.io.readers import read_preproc_stage

from .artifacts import inflate_bad_annotations
from .subjects import select_subjects
from .timing import benchmark_step
from .types import NumpyEncoder

__all__ = [
    "NumpyEncoder",
    "read_preproc_stage",
    "inflate_bad_annotations",
    "select_subjects",
    "benchmark_step",
]
