"""Pipeline modules that edit recordings with keyword rules."""
import pyBrainAnalyzIR.dataclasses.dataset
from pyBrainAnalyzIR.dataclasses.options_variables import BooleanOption, ObjectOption, OptionsDict
from pyBrainAnalyzIR.pipelines.pipeline import cedalion_module
from pyBrainAnalyzIR.utils.rules_helpers import (
    RuleError, RuleSet, apply_rules, recording_source_path, validate_ruleset)


class RuleSetOption(ObjectOption):
    """Option that accepts rules, a RuleSet or a JSON recipe path and stores a checked RuleSet."""

    def validate(self, value):
        ruleset = value if isinstance(value, RuleSet) else RuleSet(value)
        errors = validate_ruleset(ruleset)
        if errors:
            raise RuleError("The ruleset has problems:\n  " + "\n  ".join(errors))
        return ruleset


class demographics_rules(cedalion_module):
    """Create or edit demographics with a keyword ruleset (see ``rules_helpers``).

    ``job.ruleset`` accepts a list of rule dictionaries, a
    :class:`~pyBrainAnalyzIR.utils.rules_helpers.RuleSet`, or the path of a
    JSON recipe file.  After :meth:`run`, ``job.messages`` lists per-file
    warnings (e.g. names that did not fit a split pattern).

    Notebook examples: ``examples/22_Rule_based_editing_Demographics.ipynb``.
    Direct dependency: :func:`pyBrainAnalyzIR.utils.rules_helpers.apply_rules`.
    Tests: ``tests/test_rules_helpers.py``.
    """

    def __init__(self, previous_job=None):
        self.name = "Demographics Rules"
        self.advanced_module = True
        self._cite = None
        self.options = OptionsDict({
            'ruleset': RuleSetOption(RuleSet(), description='Rules to apply',
                                     help='A list of rules, a RuleSet, or the path of a JSON recipe file.',
                                     formatter=lambda opt: f"<RuleSet: {len(opt.value)} rules>"),
            'verbose': BooleanOption(True, description='Print warnings',
                                     help='Print a warning for each file a rule could not be applied to.'),
        })
        self.inputName = None
        self.outputName = None
        self.description = "Create or edit demographics using keyword rules (e.g. from the file name)"
        self.previous_job = previous_job
        self.messages = []

    @property
    def ruleset(self):
        return self.options['ruleset']

    @ruleset.setter
    def ruleset(self, value):
        self.options['ruleset'] = value

    def _runlocal(self, data):
        is_dataset = isinstance(data, pyBrainAnalyzIR.dataclasses.dataset.DataSet)
        self.messages = []
        for index, rec in enumerate(data.dataset if is_dataset else [data], 1):
            source = recording_source_path(rec)
            label = source.name if source is not None else f"recording {index}"
            for message in apply_rules(rec, self.ruleset):
                self.messages.append(f"{label}: {message}")
        if is_dataset:
            data._sync_bids_descriptions()
        if self.options['verbose']:
            for message in self.messages:
                print(f"Warning: {message}")
        return data
