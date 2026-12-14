"""Compatibility imports for historical real-backend commands and notebooks.

The authoritative runtime is llm_triage.backends.admission. Keep this shim so
existing reproduction kits and external scripts do not need an import migration.
"""
from llm_triage.backends.admission import (
    ADMIT, DEFER, DROP, FEATURES, Actor, RealAdmission, drop_allowed, fcfs_action,
)

__all__ = [
    'ADMIT', 'DEFER', 'DROP', 'FEATURES', 'Actor', 'RealAdmission',
    'drop_allowed', 'fcfs_action',
]
