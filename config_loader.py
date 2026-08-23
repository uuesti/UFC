"""Strict YAML configuration loading for the training entry point."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a YAML configuration cannot be mapped to CLI arguments."""


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys."""


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found an unhashable mapping key",
                key_node.start_mark,
            ) from exc
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _coerce_item(
    action: argparse.Action,
    value: Any,
    *,
    section: str,
    key: str,
) -> Any:
    if isinstance(value, bool) and action.type in {int, float}:
        raise ConfigError(
            f"{section}.{key} must be {action.type.__name__}, not bool."
        )

    if action.type is None:
        coerced = value
    else:
        try:
            coerced = action.type(value)
        except (TypeError, ValueError) as exc:
            type_name = getattr(action.type, "__name__", str(action.type))
            raise ConfigError(
                f"{section}.{key} cannot be converted to {type_name}: "
                f"{value!r}."
            ) from exc

    if action.choices is not None and coerced not in action.choices:
        choices = ", ".join(str(choice) for choice in action.choices)
        raise ConfigError(
            f"{section}.{key}={coerced!r} is invalid; choose from {choices}."
        )
    return coerced


def _coerce_action_value(
    action: argparse.Action,
    value: Any,
    *,
    section: str,
    key: str,
) -> Any:
    if value is None:
        return None

    if isinstance(action, argparse.BooleanOptionalAction):
        if not isinstance(value, bool):
            raise ConfigError(f"{section}.{key} must be true or false.")
        return value

    expects_sequence = action.nargs in {"+", "*"} or isinstance(
        action.nargs, int
    )
    if expects_sequence:
        if (
            not isinstance(value, Sequence)
            or isinstance(value, (str, bytes, bytearray))
        ):
            raise ConfigError(f"{section}.{key} must be a YAML list.")
        values = list(value)
        if action.nargs == "+" and not values:
            raise ConfigError(f"{section}.{key} must not be empty.")
        if isinstance(action.nargs, int) and len(values) != action.nargs:
            raise ConfigError(
                f"{section}.{key} must contain exactly {action.nargs} values."
            )
        return [
            _coerce_item(action, item, section=section, key=key)
            for item in values
        ]

    if isinstance(value, (Mapping, list, tuple)):
        raise ConfigError(f"{section}.{key} must be a scalar value.")
    return _coerce_item(action, value, section=section, key=key)


def load_dataset_defaults(
    config_path: str | Path,
    selected_dataset: str,
    parser: argparse.ArgumentParser,
    normalize_dataset: Callable[[str], str],
) -> dict[str, Any]:
    """Load and validate one dataset section from a multi-dataset YAML file.

    Every leaf key must be the ``argparse`` destination name of a public CLI
    option. All sections are validated on every load to detect stale or
    misspelled settings.
    """

    path = Path(config_path).expanduser()
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")

    try:
        payload = yaml.load(
            path.read_text(encoding="utf-8"),
            Loader=_UniqueKeySafeLoader,
        )
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read YAML configuration {path}: {exc}") from exc

    if not isinstance(payload, Mapping) or not payload:
        raise ConfigError(
            "The YAML root must be a nonempty mapping of dataset sections."
        )

    actions = {
        action.dest: action
        for action in parser._actions
        if action.dest not in {"help", "config"}
    }
    validated_sections: dict[str, dict[str, Any]] = {}

    for raw_section, raw_values in payload.items():
        if not isinstance(raw_section, str):
            raise ConfigError("Every top-level YAML section name must be a string.")
        try:
            section = normalize_dataset(raw_section)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                f"Unsupported dataset section {raw_section!r}."
            ) from exc
        if section in validated_sections:
            raise ConfigError(
                f"Duplicate dataset section after normalization: {section}."
            )
        if not isinstance(raw_values, Mapping):
            raise ConfigError(f"Section {raw_section!r} must be a mapping.")
        non_string_keys = [
            key for key in raw_values if not isinstance(key, str)
        ]
        if non_string_keys:
            raise ConfigError(
                f"Section {section} contains a non-string parameter name."
            )

        unknown = sorted(set(raw_values) - set(actions))
        if unknown:
            raise ConfigError(
                f"Section {section} contains unknown parameter(s): "
                f"{', '.join(unknown)}."
            )

        configured_dataset = raw_values.get("dataset", section)
        try:
            configured_dataset = normalize_dataset(str(configured_dataset))
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                f"{section}.dataset={configured_dataset!r} is unsupported."
            ) from exc
        if configured_dataset != section:
            raise ConfigError(
                f"Section {section} declares dataset={configured_dataset!r}."
            )

        values: dict[str, Any] = {"dataset": section}
        for key, value in raw_values.items():
            if key == "dataset":
                continue
            values[key] = _coerce_action_value(
                actions[key],
                value,
                section=section,
                key=key,
            )
        validated_sections[section] = values

    try:
        selected = normalize_dataset(selected_dataset)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"Unsupported selected dataset {selected_dataset!r}."
        ) from exc
    if selected not in validated_sections:
        available = ", ".join(validated_sections)
        raise ConfigError(
            f"Dataset {selected} is not present in {path.name}; "
            f"available sections: {available}."
        )
    return validated_sections[selected]
