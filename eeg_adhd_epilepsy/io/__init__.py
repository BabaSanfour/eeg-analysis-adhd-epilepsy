"""EEG I/O sub-package.

Public surface
--------------
- ``bids``              — explicit BIDS entities, discovery and EEG loading
- ``report_paths``      — canonical subject and dataset-summary report directories
- ``ingest``            — raw recording discovery and ``.pnt`` parsing
- ``readers``           — low-level readers and tabular writers for BIDS and EEG data
"""

from eeg_adhd_epilepsy.io.readers import write_table

__all__ = ["write_table"]
