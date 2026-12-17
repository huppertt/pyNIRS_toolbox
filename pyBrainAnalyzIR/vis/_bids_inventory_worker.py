"""Subprocess entry point for loading BIDS metadata without blocking Qt."""

from __future__ import annotations

import contextlib
import json
import sys
import traceback
from pathlib import Path


def _send(message: dict) -> None:
    sys.__stdout__.write(json.dumps(message, allow_nan=False) + "\n")
    sys.__stdout__.flush()


def main(folder: str) -> int:
    try:
        # Keep library startup output out of the JSON-lines protocol.
        with contextlib.redirect_stdout(sys.stderr):
            from pyBrainAnalyzIR.io import bids_metadata
            from pyBrainAnalyzIR.utils.rules_helpers import RuleSet
            from pyBrainAnalyzIR.utils.stimulus_rules_io import read_bundle
            from pyBrainAnalyzIR.vis.dataset_bids_manager import _bids_inventory_row

        root = Path(folder)
        _send({"type": "status", "text": "Searching for BIDS recordings..."})
        files = bids_metadata.bids_snirf_files(root)
        has_data = bool(
            files or (root / "dataset_description.json").exists()
            or (root / "participants.tsv").exists()
        )
        _send({"type": "status", "text": "Reading dataset information..."})
        info = bids_metadata.read_bids_folder_info(root) if has_data else None
        rules_path = root / "analysis" / "bids_import" / "demographics_rules.json"
        ruleset = (
            RuleSet.from_json(str(rules_path)).to_dict()
            if rules_path.exists() else RuleSet().to_dict()
        )
        stimulus_rules = read_bundle(root)
        errors = RuleSet(ruleset.get("rules", [])).validate()
        if errors:
            raise ValueError("Invalid demographics rules:\n  " + "\n  ".join(errors))
        rows, failures = [], []
        _send({"type": "progress", "done": 0, "total": len(files)})
        for index, path in enumerate(files):
            _send({"type": "progress", "done": index, "total": len(files), "file": str(path)})
            try:
                rows.append(_bids_inventory_row(path, root))
            except Exception as exc:  # noqa: BLE001 - report each unreadable recording
                failures.append(f"{path}: {type(exc).__name__}: {exc}")
            _send({"type": "progress", "done": index + 1, "total": len(files)})
        _send({"type": "result", "has_data": has_data, "info": info,
               "rows": rows, "failures": failures, "ruleset": ruleset,
               "stimulus_rules": stimulus_rules})
        return 0
    except Exception:  # noqa: BLE001 - surface loader failures to the parent
        traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
