"""Keyword-based rules for editing recording demographics.

A *ruleset* is a list of plain dictionaries, so it can be written directly in
Python or saved to / loaded from a readable JSON "recipe" file.  Every rule is
either an action that always runs or an ``if`` / ``then`` / ``else`` block::

    [
        {"if": {"check": "FILENAME", "contains": "baby"},
         "then": {"set": "DEMOGRAPHICS['relationship']", "to": "baby"},
         "else": {"set": "DEMOGRAPHICS['relationship']", "to": "mother"}},

        {"split": "FILENAME",
         "pattern": "{PAIR}-pair-{VISIT}-{RELATIONSHIP}_{SCAN}.snirf",
         "into": "VARIABLE"},
        {"set": "DEMOGRAPHICS['visit']", "from": "VARIABLE['VISIT']"},
        {"set": "DEMOGRAPHICS['subject']", "template": "{PAIR}_{RELATIONSHIP}"},
    ]

String templates use ``{field}`` to read demographics, falling back to variables.
Use ``{DEMOGRAPHICS['field']}`` or ``{VARIABLE['field']}`` to select explicitly;
``{{`` and ``}}`` produce literal braces. Missing fields raise ``RuleError``.
The existing ``to`` action remains literal and never substitutes placeholders.

Keywords name the places a rule can read or write (``FILENAME``, ``FOLDER``,
``PATH``, ``DEMOGRAPHICS``, ``VARIABLE``).  Conditions compare a keyword with
an operator (``contains``, ``matches``, ``is member of``, ``less than``, ...);
actions (``set``, ``split``, ``delete``) change the writable keywords.
Keywords, operators and actions are held in registries so new ones can be
added with :func:`register_keyword`, :func:`register_operator` and
:func:`register_action`.

Notebook examples: ``examples/22_Rule_based_editing_Demographics.ipynb``.
Direct callers: :class:`pyBrainAnalyzIR.pipelines.modules.rules.demographics_rules`.
Tests: ``tests/test_rules_helpers.py``.
"""
from __future__ import annotations

import copy
import difflib
import json
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from string import Formatter
from typing import Any, Callable

__all__ = [
    "RuleContext", "RuleSet", "RuleError",
    "register_keyword", "register_operator", "register_action",
    "keywords", "operators", "actions",
    "recording_source_path", "apply_rules", "validate_ruleset", "describe_ruleset",
    "load_ruleset", "save_ruleset", "split_by_pattern",
]

RULESET_TYPE = "demographics_rules"
RULESET_VERSION = 1
_MISSING = object()


class RuleError(ValueError):
    """Raised when a ruleset is malformed or cannot be executed."""


def _normalise(name: str) -> str:
    return re.sub(r"[\s_\-]+", "", str(name)).casefold()


# --------------------------------------------------------------------------- context


@dataclass
class RuleContext:
    """Everything one rule can see while it runs for a single recording."""

    path: Path | None
    demographics: dict
    variables: dict = field(default_factory=dict)
    recording: Any = None
    messages: list = field(default_factory=list)

    def warn(self, message: str):
        self.messages.append(message)


_SOURCE_KEYS = ("source_file", "NIRxSourceFile", "SourceFile", "source_path", "filename")


def recording_source_path(recording) -> Path | None:
    """Return the file a recording was loaded from, if the loader recorded it."""
    meta = getattr(recording, "meta_data", {}) or {}
    for key in _SOURCE_KEYS:
        value = meta.get(key)
        if isinstance(value, (str, Path)) and str(value).strip():
            return Path(value)
    description = getattr(recording, "description", None)
    if isinstance(description, (str, Path)) and Path(description).suffix:
        return Path(description)
    return None


# --------------------------------------------------------------------------- keywords


@dataclass
class Keyword:
    name: str
    getter: Callable[[RuleContext], Any]
    container: Callable[[RuleContext], dict] | None = None
    description: str = ""
    aliases: tuple = ()

    @property
    def writable(self) -> bool:
        return self.container is not None


_KEYWORDS: dict[str, Keyword] = {}


def register_keyword(name, getter=None, container=None, description="", aliases=()):
    """Add a keyword.

    ``getter(context)`` returns the keyword's value (read-only keywords).
    ``container(context)`` returns a dict for read/write keywords, whose
    fields are addressed as ``NAME['field']``.
    """
    if getter is None and container is None:
        raise ValueError("A keyword needs a getter or a container")
    if getter is None:
        getter = container
    keyword = Keyword(name.upper(), getter, container, description, tuple(aliases))
    for label in (name, *aliases):
        _KEYWORDS[_normalise(label)] = keyword
    return keyword


def keywords() -> dict[str, str]:
    """Return ``{keyword: description}`` for every registered keyword."""
    unique = {kw.name: kw for kw in _KEYWORDS.values()}
    return {
        name: f"{kw.description} ({'read/write' if kw.writable else 'read-only'})"
        for name, kw in unique.items()
    }


register_keyword(
    "FILENAME", lambda ctx: ctx.path.name if ctx.path else None,
    description="Name of the data file, e.g. '4058-pair-v1-baby_001.snirf'",
    aliases=("FILE",))
register_keyword(
    "FOLDER", lambda ctx: str(ctx.path.parent) if ctx.path else None,
    description="Full path of the folder holding the data file", aliases=("DIRECTORY",))
register_keyword(
    "PATH", lambda ctx: str(ctx.path) if ctx.path else None,
    description="Full path of the data file (folder and file name)", aliases=("FILEPATH",))
register_keyword(
    "DEMOGRAPHICS", container=lambda ctx: ctx.demographics,
    description="The recording's demographics (e.g. DEMOGRAPHICS['age'])",
    aliases=("DEMOGRAPHIC",))
register_keyword(
    "VARIABLE", container=lambda ctx: ctx.variables,
    description="Temporary values that only exist while the rules run on one file",
    aliases=("VARIABLES", "VAR"))


_REFERENCE = re.compile(
    r"""^\s*(?P<keyword>[A-Za-z_]+)\s*
        (?:\[\s*(?P<quote>['"]?)(?P<field>.*?)(?P=quote)\s*\]
          |\.(?P<attr>[A-Za-z_][\w ]*))?\s*$""",
    re.VERBOSE,
)


@dataclass
class Reference:
    keyword: Keyword
    field: str | None

    def __str__(self):
        return self.keyword.name if self.field is None else f"{self.keyword.name}['{self.field}']"


def _lookup_keyword(name: str) -> Keyword:
    keyword = _KEYWORDS.get(_normalise(name))
    if keyword is None:
        known = sorted({kw.name for kw in _KEYWORDS.values()})
        hint = difflib.get_close_matches(str(name).upper(), known, n=1)
        suggestion = f" Did you mean {hint[0]}?" if hint else ""
        raise RuleError(f"Unknown keyword '{name}'.{suggestion} Known keywords: {', '.join(known)}")
    return keyword


def parse_reference(text) -> Reference:
    """Parse ``KEYWORD`` or ``KEYWORD['field']`` into a :class:`Reference`."""
    match = _REFERENCE.match(str(text)) if isinstance(text, str) else None
    if match is None:
        raise RuleError(f"'{text}' is not a keyword such as FILENAME or DEMOGRAPHICS['age']")
    field_name = match.group("field") if match.group("field") is not None else match.group("attr")
    if field_name is not None:
        field_name = field_name.strip()
        if not field_name:
            raise RuleError(f"'{text}' has an empty field name")
    return Reference(_lookup_keyword(match.group("keyword")), field_name)


def _is_reference(text) -> bool:
    try:
        parse_reference(text)
        return True
    except RuleError:
        return False


def _read(reference: Reference, ctx: RuleContext, default=None):
    value = reference.keyword.getter(ctx)
    if reference.field is None:
        return value
    if not isinstance(value, dict):
        raise RuleError(f"{reference.keyword.name} has no fields; use {reference.keyword.name} on its own")
    return value.get(reference.field, default)


def _writable_container(reference: Reference, ctx: RuleContext) -> dict:
    if not reference.keyword.writable:
        raise RuleError(f"{reference.keyword.name} is read-only and cannot be changed")
    return reference.keyword.container(ctx)


# --------------------------------------------------------------------------- operators


@dataclass
class Operator:
    name: str
    function: Callable[..., bool]
    description: str = ""
    needs_value: bool = True
    aliases: tuple = ()


_OPERATORS: dict[str, Operator] = {}


def register_operator(name, function, description="", needs_value=True, aliases=(), negate=True):
    """Add a comparison operator.

    ``function(left, right, case_sensitive)`` returns ``True``/``False``.
    Unless ``negate`` is false a matching ``not <name>`` operator is added too.
    """
    operator = Operator(name, function, description, needs_value, tuple(aliases))
    for label in (name, *aliases):
        _OPERATORS[_normalise(label)] = operator
    if negate:
        def opposite(left, right, case_sensitive, _f=function):
            return not _f(left, right, case_sensitive)
        words = [alias for alias in (name, *aliases) if alias[0] not in "<>=!"]
        negated = [f"is not {w[3:]}" if w.startswith("is ") else f"not {w}" for w in words]
        register_operator(negated[0], opposite, f"Opposite of '{name}'", needs_value,
                          tuple(negated[1:]) + tuple(f"not {w}" for w in words), negate=False)
    return operator


def operators() -> dict[str, str]:
    """Return ``{operator: description}`` for every registered operator."""
    return {op.name: op.description for op in {id(op): op for op in _OPERATORS.values()}.values()}


def _as_list(value):
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _is_empty(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str):
        return value.strip().casefold() in {"", "n/a", "na", "nan", "none", "null"}
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return False


def _text(value, case_sensitive) -> str:
    value = getattr(value, "magnitude", value)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = "" if value is None else str(value)
    return text if case_sensitive else text.casefold()


def _number(value):
    value = getattr(value, "magnitude", value)
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _contains(left, right, case_sensitive):
    if _is_empty(left):
        return False
    text = _text(left, case_sensitive)
    return any(_text(item, case_sensitive) in text for item in _as_list(right))


def _equal(left, right, case_sensitive):
    a, b = _number(left), _number(right)
    if a is not None and b is not None:
        return a == b
    return _text(left, case_sensitive) == _text(right, case_sensitive)


def _matches(left, right, case_sensitive):
    return any(_equal(left, item, case_sensitive) for item in _as_list(right))


def _starts_with(left, right, case_sensitive):
    text = _text(left, case_sensitive)
    return not _is_empty(left) and any(text.startswith(_text(r, case_sensitive)) for r in _as_list(right))


def _ends_with(left, right, case_sensitive):
    text = _text(left, case_sensitive)
    return not _is_empty(left) and any(text.endswith(_text(r, case_sensitive)) for r in _as_list(right))


def _regex(left, right, case_sensitive):
    flags = 0 if case_sensitive else re.IGNORECASE
    return not _is_empty(left) and any(re.search(str(r), _text(left, True), flags) for r in _as_list(right))


def _numeric(compare):
    def function(left, right, case_sensitive):
        a, b = _number(left), _number(right)
        return a is not None and b is not None and compare(a, b)
    return function


register_operator("contains", _contains, "Text contains the value (or any value in a list)",
                  aliases=("has", "includes"))
register_operator("matches", _matches, "Exactly equals the value (or any value in a list)",
                  aliases=("equals", "is", "==", "exactly matches"))
register_operator("is member of", _matches, "Is one of the values in a list",
                  aliases=("ismember", "in", "is in", "one of"))
register_operator("starts with", _starts_with, "Text begins with the value", aliases=("begins with",))
register_operator("ends with", _ends_with, "Text ends with the value")
register_operator("matches pattern", _regex, "Matches a regular expression (advanced)",
                  aliases=("regex", "regexp"))
register_operator("less than", _numeric(lambda a, b: a < b), "Number is smaller than the value",
                  aliases=("<", "lt"), negate=False)
register_operator("less than or equal", _numeric(lambda a, b: a <= b), "Number is at most the value",
                  aliases=("<=", "le", "at most"), negate=False)
register_operator("greater than", _numeric(lambda a, b: a > b), "Number is larger than the value",
                  aliases=(">", "gt", "more than"), negate=False)
register_operator("greater than or equal", _numeric(lambda a, b: a >= b), "Number is at least the value",
                  aliases=(">=", "ge", "at least"), negate=False)
register_operator("is empty", lambda left, right, cs: _is_empty(left), "Has no value",
                  needs_value=False, aliases=("is missing",), negate=False)
register_operator("is not empty", lambda left, right, cs: not _is_empty(left), "Has a value",
                  needs_value=False, aliases=("exists", "is not missing"), negate=False)
_OPERATORS[_normalise("!=")] = _OPERATORS[_normalise("not matches")]


def _lookup_operator(name) -> Operator:
    operator = _OPERATORS.get(_normalise(name))
    if operator is None:
        known = sorted(operators())
        hint = difflib.get_close_matches(str(name).lower(), known, n=1)
        suggestion = f" Did you mean '{hint[0]}'?" if hint else ""
        raise RuleError(f"Unknown operator '{name}'.{suggestion} Known operators: {', '.join(known)}")
    return operator


# --------------------------------------------------------------------------- conditions

_CONDITION_OPTIONS = {"check", "case_sensitive", "case sensitive", "comment", "value"}
_GROUPS = {"all": all, "and": all, "any": any, "or": any}


def _split_condition(condition: dict):
    """Return ``(reference, operator, value)`` for ``{"check": ..., "<operator>": value}``."""
    if "check" not in condition:
        raise RuleError(f"Condition {condition} needs a 'check' entry naming a keyword")
    reference = parse_reference(condition["check"])
    if "operator" in condition:
        operator, value = _lookup_operator(condition["operator"]), condition.get("value", _MISSING)
    else:
        candidates = [key for key in condition if key not in _CONDITION_OPTIONS]
        if len(candidates) != 1:
            raise RuleError(
                f"Condition {condition} must have exactly one operator, e.g. "
                "{'check': 'FILENAME', 'contains': 'baby'}")
        operator, value = _lookup_operator(candidates[0]), condition[candidates[0]]
    if operator.needs_value and value is _MISSING:
        raise RuleError(f"Operator '{operator.name}' needs a value to compare against")
    return reference, operator, value


def _evaluate(condition, ctx: RuleContext) -> bool:
    if isinstance(condition, list):
        return all(_evaluate(item, ctx) for item in condition)
    if not isinstance(condition, dict):
        raise RuleError(f"Condition {condition!r} must be a dictionary")
    for key, combine in _GROUPS.items():
        if key in condition:
            return combine(_evaluate(item, ctx) for item in _as_list(condition[key]))
    if "not" in condition:
        return not _evaluate(condition["not"], ctx)
    reference, operator, value = _split_condition(condition)
    case_sensitive = bool(condition.get("case_sensitive", condition.get("case sensitive", False)))
    if isinstance(value, str) and _is_reference(value) and parse_reference(value).field is not None:
        value = _read(parse_reference(value), ctx)
    return bool(operator.function(_read(reference, ctx), value, case_sensitive))


def _describe_condition(condition) -> str:
    if isinstance(condition, list):
        return " AND ".join(_describe_condition(item) for item in condition)
    for key, combine in _GROUPS.items():
        if key in condition:
            joiner = " AND " if combine is all else " OR "
            return "(" + joiner.join(_describe_condition(c) for c in _as_list(condition[key])) + ")"
    if "not" in condition:
        return f"NOT ({_describe_condition(condition['not'])})"
    reference, operator, value = _split_condition(condition)
    text = f"{reference} {operator.name}"
    return text if not operator.needs_value else f"{text} {value!r}"


# --------------------------------------------------------------------------- actions


@dataclass
class Action:
    name: str
    function: Callable[[dict, RuleContext], None]
    describe: Callable[[dict], str]
    description: str = ""
    validate: Callable[[dict], None] | None = None
    aliases: tuple = ()


_ACTIONS: dict[str, Action] = {}


def register_action(name, function, describe, description="", validate=None, aliases=()):
    """Add an action.  ``function(step, context)`` performs it; the action's
    name is the dictionary key that identifies it, e.g. ``{"set": ...}``."""
    action = Action(name, function, describe, description, validate, tuple(aliases))
    for label in (name, *aliases):
        _ACTIONS[_normalise(label)] = action
    return action


def actions() -> dict[str, str]:
    """Return ``{action: description}`` for every registered action."""
    return {a.name: a.description for a in {id(a): a for a in _ACTIONS.values()}.values()}


def _find_action(step: dict):
    found = [(key, _ACTIONS[_normalise(key)]) for key in step if _normalise(key) in _ACTIONS]
    if len(found) != 1:
        known = ", ".join(sorted(actions()))
        raise RuleError(f"Step {step} must contain exactly one action ({known}) or an 'if'")
    return found[0]


def _single(value):
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return value[0]
    return value


def _target(step, key):
    reference = parse_reference(step[key])
    if reference.field is None:
        raise RuleError(f"'{step[key]}' needs a field name, e.g. {reference.keyword.name}['age']")
    if not reference.keyword.writable:
        raise RuleError(f"{reference.keyword.name} is read-only and cannot be changed")
    return reference


def _validate_set(step):
    _target(step, _find_action(step)[0])
    if sum(key in step for key in ("to", "from", "template")) != 1:
        raise RuleError(f"'set' needs one of 'to', 'from', or 'template': {step}")
    if "from" in step:
        parse_reference(step["from"])
    if "template" in step:
        _template_parts(step["template"])


def _template_parts(template):
    if not isinstance(template, str):
        raise RuleError("A string template must be text")
    try:
        parts = list(Formatter().parse(template))
    except ValueError as exc:
        raise RuleError(f"Invalid string template: {exc}") from exc
    for _, placeholder, specification, conversion in parts:
        if placeholder is not None and (not placeholder or specification or conversion):
            raise RuleError("Use {field} or {DEMOGRAPHICS['field']} placeholders")
        if placeholder is not None and _is_reference(placeholder):
            parse_reference(placeholder)
    return parts


def _render_template(template, ctx):
    """Bare fields prefer demographics; explicit keyword fields disambiguate."""
    pieces = []
    for literal, placeholder, _, _ in _template_parts(template):
        pieces.append(literal)
        if placeholder is None:
            continue
        references = (
            [parse_reference(placeholder)] if _is_reference(placeholder)
            else [parse_reference(f"{keyword}[{placeholder!r}]")
                  for keyword in ("DEMOGRAPHICS", "VARIABLE")]
        )
        value = _MISSING
        for reference in references:
            value = _read(reference, ctx, _MISSING)
            if value is not _MISSING:
                break
        if value is _MISSING:
            raise RuleError(f"String template field {placeholder!r} does not exist")
        pieces.append(str(value))
    return "".join(pieces)


def _run_set(step, ctx):
    reference = _target(step, _find_action(step)[0])
    if "from" in step:
        source = parse_reference(step["from"])
        value = _read(source, ctx, _MISSING)
        if value is _MISSING:
            ctx.warn(f"{source} does not exist; {reference} was not changed")
            return
    elif "template" in step:
        value = _render_template(step["template"], ctx)
    else:
        value = _single(copy.deepcopy(step["to"]))
    _writable_container(reference, ctx)[reference.field] = value


def _describe_set(step):
    target = parse_reference(step[_find_action(step)[0]])
    if "from" in step:
        return f"set {target} to the value of {parse_reference(step['from'])}"
    if "template" in step:
        return f"set {target} using string template {step['template']!r}"
    return f"set {target} to {_single(step['to'])!r}"


_PLACEHOLDER = re.compile(r"\{([^{}]*)\}")


def split_by_pattern(text, pattern, case_sensitive=False) -> dict | None:
    """Split ``text`` using a ``{NAME}`` template; return ``None`` if it does not fit.

    ``{}`` or ``{*}`` matches text that should be ignored.  For example
    ``split_by_pattern('4058-pair-v1-baby_001.snirf',
    '{PAIR}-pair-{VISIT}-{RELATIONSHIP}_{SCAN}.snirf')`` returns
    ``{'PAIR': '4058', 'VISIT': 'v1', 'RELATIONSHIP': 'baby', 'SCAN': '001'}``.
    """
    names, parts, position = [], [], 0
    for match in _PLACEHOLDER.finditer(pattern):
        parts.append(re.escape(pattern[position:match.start()]))
        name = match.group(1).strip()
        if name in {"", "*"}:
            parts.append(".*?")
        else:
            if name in names:
                raise RuleError(f"Pattern '{pattern}' uses {{{name}}} more than once")
            parts.append(f"(?P<g{len(names)}>.+?)")
            names.append(name)
        position = match.end()
    parts.append(re.escape(pattern[position:]))
    if not names:
        raise RuleError(f"Pattern '{pattern}' has no {{NAME}} placeholders")
    found = re.fullmatch("".join(parts), str(text), 0 if case_sensitive else re.IGNORECASE)
    if found is None:
        return None
    return {name: found.group(f"g{index}") for index, name in enumerate(names)}


def _validate_split(step):
    key = _find_action(step)[0]
    parse_reference(step[key])
    if "pattern" not in step or "into" not in step:
        raise RuleError(f"'split' needs a 'pattern' and an 'into' keyword: {step}")
    split_by_pattern("", step["pattern"])
    into = parse_reference(step["into"])
    if into.field is not None or not into.keyword.writable:
        raise RuleError(f"'into' must be a writable keyword such as DEMOGRAPHICS or VARIABLE, not {into}")


def _run_split(step, ctx):
    source = parse_reference(step[_find_action(step)[0]])
    text = _read(source, ctx)
    case_sensitive = bool(step.get("case_sensitive", False))
    values = None if _is_empty(text) else split_by_pattern(text, step["pattern"], case_sensitive)
    if values is None:
        ctx.warn(f"{source} ({text!r}) does not fit the pattern '{step['pattern']}'")
        return
    _writable_container(parse_reference(step["into"]), ctx).update(values)


def _describe_split(step):
    source = parse_reference(step[_find_action(step)[0]])
    return f"split {source} using '{step['pattern']}' into {parse_reference(step['into'])}"


def _validate_delete(step):
    _target(step, _find_action(step)[0])


def _run_delete(step, ctx):
    reference = _target(step, _find_action(step)[0])
    _writable_container(reference, ctx).pop(reference.field, None)


def _validate_import(step):
    settings = step.get(_find_action(step)[0])
    if not isinstance(settings, dict):
        raise RuleError("'import' needs {'file': path, 'match': [column, ...]}")
    path = settings.get("file")
    if not isinstance(path, str) or not path.strip():
        raise RuleError("'import.file' must be a non-empty Excel file path")
    match = settings.get("match")
    if not isinstance(match, list) or not match or not all(
        isinstance(column, str) and column.strip() for column in match
    ):
        raise RuleError("'import.match' must contain one or more demographic column names")
    if len(set(column.casefold() for column in match)) != len(match):
        raise RuleError("'import.match' cannot contain duplicate column names")
    if not Path(path).is_file():
        raise RuleError(f"Excel file does not exist: {path}")


@lru_cache(maxsize=8)
def _read_excel_records(path: str, modified_ns: int, size: int):
    import pandas as pd

    frame = pd.read_excel(path, dtype=object)
    frame.columns = [str(column).strip() for column in frame.columns]
    if len({column.casefold() for column in frame.columns}) != len(frame.columns):
        raise RuleError("Excel file has duplicate column names (ignoring capitalization)")
    frame = frame.astype(object).where(pd.notna(frame), None)
    return tuple(frame.to_dict(orient="records"))


def _python_excel_value(value):
    if value is None:
        return None
    try:
        import pandas as pd
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        value = value.item()
    if hasattr(value, "isoformat") and not isinstance(value, str):
        return value.isoformat()
    return value


def _run_import(step, ctx):
    settings = step[_find_action(step)[0]]
    path = Path(settings["file"]).expanduser()
    stat = path.stat()
    records = _read_excel_records(str(path), stat.st_mtime_ns, stat.st_size)
    excel_columns = {
        column.casefold(): column for column in records[0]
    } if records else {}
    match_columns = settings["match"]
    missing_columns = [
        column for column in match_columns
        if column.casefold() not in excel_columns
    ]
    if missing_columns:
        raise RuleError(
            "Excel file is missing match column(s): " + ", ".join(missing_columns)
        )
    demographics_by_casefold = {
        column.casefold(): column for column in ctx.demographics
    }
    missing_demographics = [
        column for column in match_columns
        if column.casefold() != "filename"
        and column.casefold() not in demographics_by_casefold
    ]
    if missing_demographics:
        ctx.warn(
            "Recording has no value for demographic match column(s): "
            + ", ".join(missing_demographics)
        )
        return

    def match_value(column):
        if column.casefold() == "filename":
            return ctx.path.name if ctx.path is not None else None
        return ctx.demographics.get(demographics_by_casefold[column.casefold()])

    matches = []
    for record in records:
        if all(
            not _is_empty(match_value(column))
            and _equal(
                match_value(column),
                _python_excel_value(record[excel_columns[column.casefold()]]), False,
            )
            for column in match_columns
        ):
            matches.append(record)
    if not matches:
        ctx.warn(
            f"No row in '{path.name}' matched "
            + ", ".join(f"{key}={ctx.demographics.get(demographics_by_casefold[key.casefold()])!r}"
                        for key in match_columns)
        )
        return
    if len(matches) > 1:
        ctx.warn(
            f"{len(matches)} rows in '{path.name}' matched; demographics were not changed"
        )
        return
    match_names = {column.casefold() for column in match_columns}
    for excel_column, value in matches[0].items():
        if excel_column.casefold() in match_names | {"filename", "file"}:
            continue
        value = _python_excel_value(value)
        if value is None:
            continue
        existing_name = next(
            (key for key in ctx.demographics if key.casefold() == excel_column.casefold()),
            excel_column,
        )
        ctx.demographics[existing_name] = value


def _describe_import(step):
    settings = step[_find_action(step)[0]]
    return f"import '{settings['file']}' matching " + " AND ".join(
        f"'{column}'" for column in settings.get("match", [])
    )


register_action("set", _run_set, _describe_set,
                "Set a field 'to' a value or 'from' another keyword",
                _validate_set, aliases=("assign",))
register_action("split", _run_split, _describe_split,
                "Split text into fields using a {NAME} pattern",
                _validate_split, aliases=("splitstring", "split string"))
register_action("delete", _run_delete,
                lambda step: f"delete {parse_reference(step[_find_action(step)[0]])}",
                "Remove a field", _validate_delete, aliases=("remove",))
register_action(
    "import", _run_import, _describe_import,
    "Import demographic columns from an Excel file, matched on one or more existing fields",
    _validate_import,
)


# --------------------------------------------------------------------------- rules

_ELSE_IF = ("else if", "elif", "elseif", "else_if")


def _steps(value) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _else_if_blocks(rule: dict) -> list:
    blocks = []
    for key in _ELSE_IF:
        if key in rule:
            blocks.extend(_steps(rule[key]))
    return blocks


def _run_step(step, ctx: RuleContext):
    if not isinstance(step, dict):
        raise RuleError(f"Each rule must be a dictionary, got {step!r}")
    if step.get("enabled", True) is False:
        return
    if "if" in step:
        branches = [step] + _else_if_blocks(step)
        for branch in branches:
            if _evaluate(branch["if"], ctx):
                for inner in _steps(branch.get("then")):
                    _run_step(inner, ctx)
                return
        for inner in _steps(step.get("else")):
            _run_step(inner, ctx)
        return
    _find_action(step)[1].function(step, ctx)


def _validate_step(step, where, errors):
    try:
        if not isinstance(step, dict):
            raise RuleError(f"each rule must be a dictionary, got {step!r}")
        if "if" in step:
            if "then" not in step:
                raise RuleError("an 'if' needs a 'then'")
            branches = [step] + _else_if_blocks(step)
            for index, branch in enumerate(branches):
                label = where if index == 0 else f"{where} (else if #{index})"
                if not isinstance(branch, dict) or "if" not in branch or "then" not in branch:
                    errors.append(f"{label}: each 'else if' needs an 'if' and a 'then'")
                    continue
                _describe_condition(branch["if"])
                for i, inner in enumerate(_steps(branch["then"]), 1):
                    _validate_step(inner, f"{label} then step {i}", errors)
            for i, inner in enumerate(_steps(step.get("else")), 1):
                _validate_step(inner, f"{where} else step {i}", errors)
            return
        action = _find_action(step)[1]
        if action.validate is not None:
            action.validate(step)
    except RuleError as error:
        errors.append(f"{where}: {error}")


def _rules_list(ruleset) -> list:
    if isinstance(ruleset, RuleSet):
        return ruleset.rules
    if isinstance(ruleset, (str, Path)):
        return load_ruleset(ruleset).rules
    if isinstance(ruleset, dict):
        return list(ruleset.get("rules", [ruleset]))
    if ruleset is None:
        return []
    return list(ruleset)


def validate_ruleset(ruleset) -> list[str]:
    """Return a list of human-readable problems (empty when the rules are valid)."""
    errors: list[str] = []
    for index, rule in enumerate(_rules_list(ruleset), 1):
        name = rule.get("name") if isinstance(rule, dict) else None
        _validate_step(rule, f"Rule {index}" + (f" ({name})" if name else ""), errors)
    return errors


def _describe_step(step, indent: int) -> list[str]:
    pad = "    " * indent
    if "if" in step:
        lines = []
        for index, branch in enumerate([step] + _else_if_blocks(step)):
            word = "IF" if index == 0 else "ELSE IF"
            lines.append(f"{pad}{word} {_describe_condition(branch['if'])} THEN")
            for inner in _steps(branch.get("then")):
                lines.extend(_describe_step(inner, indent + 1))
        if step.get("else") is not None:
            lines.append(f"{pad}ELSE")
            for inner in _steps(step["else"]):
                lines.extend(_describe_step(inner, indent + 1))
        return lines
    return [pad + _find_action(step)[1].describe(step)]


def describe_ruleset(ruleset) -> str:
    """Translate a ruleset into numbered, plain-English sentences."""
    lines = []
    for index, rule in enumerate(_rules_list(ruleset), 1):
        name = rule.get("name") if isinstance(rule, dict) else None
        disabled = " (disabled)" if isinstance(rule, dict) and rule.get("enabled", True) is False else ""
        body = _describe_step(rule, 1)
        if name:
            lines.append(f"{index}. {name}{disabled}")
            lines.extend(body)
        else:
            lines.append(f"{index}. {body[0].strip()}{disabled}")
            lines.extend(body[1:])
    return "\n".join(lines)


def apply_rules(recording, ruleset, path=None, variables=None) -> list[str]:
    """Run ``ruleset`` on one recording, editing its ``meta_data`` in place.

    Returns the list of warnings (e.g. a file name that did not fit a split
    pattern).  Raises :class:`RuleError` if the ruleset is malformed.
    """
    rules = _rules_list(ruleset)
    errors = validate_ruleset(rules)
    if errors:
        raise RuleError("The ruleset has problems:\n  " + "\n  ".join(errors))
    source = Path(path) if path is not None else recording_source_path(recording)
    ctx = RuleContext(
        source, recording.meta_data, variables=copy.deepcopy(variables or {}),
        recording=recording,
    )
    if source is None:
        ctx.warn("The recording has no source file, so FILENAME/FOLDER/PATH are empty")
    for rule in rules:
        _run_step(rule, ctx)
    return ctx.messages


# --------------------------------------------------------------------------- recipes


class RuleSet:
    """An ordered list of rules that can be shown, checked and saved as JSON.

    ``RuleSet`` behaves like a list, so rules can be added with
    :meth:`append`/``+=`` and edited by index.
    """

    def __init__(self, rules=None, name: str = "", description: str = ""):
        self.rules = copy.deepcopy(_rules_list(rules))
        self.name = name
        self.description = description

    def append(self, rule):
        self.rules.append(rule)
        return self

    def extend(self, rules):
        self.rules.extend(_rules_list(rules))
        return self

    def __iadd__(self, rules):
        return self.extend(rules)

    def __len__(self):
        return len(self.rules)

    def __iter__(self):
        return iter(self.rules)

    def __getitem__(self, index):
        return self.rules[index]

    def validate(self) -> list[str]:
        return validate_ruleset(self.rules)

    def describe(self) -> str:
        return describe_ruleset(self.rules)

    def __repr__(self):
        header = f"RuleSet '{self.name}'" if self.name else "RuleSet"
        return f"{header} ({len(self.rules)} rules)\n{self.describe()}"

    def to_dict(self) -> dict:
        return {"type": RULESET_TYPE, "version": RULESET_VERSION, "name": self.name,
                "description": self.description, "rules": copy.deepcopy(self.rules)}

    def to_json(self, path=None, indent: int = 2) -> str:
        text = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            Path(path).write_text(text + "\n", encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, source) -> "RuleSet":
        """Load from a JSON file path or a JSON string."""
        text = str(source)
        if not text.lstrip().startswith(("{", "[")):
            text = Path(source).read_text(encoding="utf-8")
        data = json.loads(text)
        if isinstance(data, list):
            return cls(data)
        return cls(data.get("rules", []), data.get("name", ""), data.get("description", ""))


def load_ruleset(source) -> RuleSet:
    """Load a recipe from a JSON file (or JSON text)."""
    return RuleSet.from_json(source)


def save_ruleset(ruleset, path) -> Path:
    """Save rules to a readable JSON recipe file."""
    ruleset = ruleset if isinstance(ruleset, RuleSet) else RuleSet(ruleset)
    ruleset.to_json(path)
    return Path(path)
