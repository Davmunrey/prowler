#!/usr/bin/env python3
"""Fail on new provider calls that read one page or ARNs tied to one partition.

Existing cases are counted in aws_api_usage_baseline.json. A count above the
baseline fails, and so does a count below it. --update-baseline only lowers the
counts; to accept a new case, raise its count by hand so that review sees it.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
import sys
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import botocore.session
import googleapiclient
from botocore import xform_name
from botocore.exceptions import DataNotFoundError, UnknownServiceError

PROVIDERS = Path("prowler/providers")
BASELINE = Path("scripts/aws_api_usage_baseline.json")

CLIENT_FACTORIES = {"client", "generate_regional_clients"}
SERVICE_ARGUMENTS = {"service", "service_name"}
# Used only for the operations that botocore ships without a paginator
TOKEN_NAME = re.compile(
    r"(next_?)?(page_?)?token|(next_?)?marker|continuationtoken", re.IGNORECASE
)
FIXED_PARTITION = "arn:aws:"
GCP_DISCOVERY = Path(googleapiclient.__file__).parent / "discovery_cache/documents"
# Fields that select a page in the request models of each SDK
REQUEST_PAGE_FIELDS = {
    "current_page",
    "marker",
    "next_token",
    "offset",
    "page",
    "page_no",
    "page_number",
}
DOCUMENTED_NODES = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)

Finding = tuple[str, int]

_session = botocore.session.get_session()


@lru_cache(maxsize=None)
def get_paged_operations(service: str) -> dict[str, frozenset[str]]:
    """Return the token parameters of every paged operation of a service."""
    try:
        model = _session.get_service_model(service)
    except (DataNotFoundError, UnknownServiceError):
        return {}
    try:
        paginators = _session.get_paginator_model(service)._paginator_config
    except (DataNotFoundError, UnknownServiceError):
        paginators = {}

    operations = {}
    for name in model.operation_names:
        operation = model.operation_model(name)
        if name in paginators:
            tokens = paginators[name]["input_token"]
            tokens = [tokens] if isinstance(tokens, str) else tokens
        elif operation.input_shape and operation.output_shape:
            tokens = [m for m in operation.input_shape.members if is_token(m)]
            if not any(is_token(m) for m in operation.output_shape.members):
                continue
        else:
            continue
        if tokens:
            operations[xform_name(name)] = frozenset(tokens)
    return operations


def is_token(member: str) -> bool:
    return TOKEN_NAME.fullmatch(member) is not None


def get_services(tree: ast.AST) -> set[str]:
    """Return the names a file may use to create its boto3 clients."""
    services = set()
    imported_factories = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "boto3"
        for alias in node.names
        if alias.name in CLIENT_FACTORIES
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            # AWSService subclasses pass __class__.__name__ as the service
            services.add(node.name.lower())
        elif isinstance(node, ast.Assign) and any(
            getattr(target, "attr", getattr(target, "id", None)) == "service_name"
            for target in node.targets
        ):
            services.update(get_strings([node.value]))
        elif isinstance(node, ast.Call) and (
            (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in CLIENT_FACTORIES | {"__init__"}
            )
            or (isinstance(node.func, ast.Name) and node.func.id in imported_factories)
        ):
            services.update(
                get_strings(
                    node.args[:1]
                    + [
                        keyword.value
                        for keyword in node.keywords
                        if keyword.arg in SERVICE_ARGUMENTS
                    ]
                )
            )
    return services


def get_strings(nodes: list[ast.expr]) -> set[str]:
    return {
        node.value
        for node in nodes
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def find_single_page_calls(tree: ast.AST) -> list[Finding]:
    """Return the paged operations that a file never calls with a page token."""
    # Services can share an operation name and use different token parameters
    operations = defaultdict(set)
    for service in get_services(tree):
        for name, tokens in get_paged_operations(service).items():
            operations[name] |= tokens

    calls = defaultdict(list)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in operations
        ):
            calls[node.func.attr].append(node)

    findings = []
    for name, nodes in calls.items():
        arguments = {keyword.arg for node in nodes for keyword in node.keywords}
        # A None argument is a **kwargs call, which may carry the token
        if None in arguments or arguments & operations[name]:
            continue
        findings.extend((name, node.lineno) for node in nodes)
    return findings


def find_fixed_partitions(tree: ast.AST) -> list[Finding]:
    """Return the string literals, docstrings aside, with an `arn:aws:` ARN."""
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, DOCUMENTED_NODES)
        and node.body
        and isinstance(node.body[0], ast.Expr)
    }
    return [
        (FIXED_PARTITION, node.lineno)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
        and FIXED_PARTITION in node.value
    ]


@lru_cache(maxsize=None)
def get_gcp_paged_methods(service: str, version: str) -> frozenset[tuple[str, ...]]:
    """Return the resource path of every method of a Google API with pages."""
    path = GCP_DISCOVERY / f"{service}.{version}.json"
    if not path.exists():
        return frozenset()

    methods = set()
    pending = [((), json.loads(path.read_text(encoding="utf-8")))]
    while pending:
        parents, resource = pending.pop()
        for name, method in resource.get("methods", {}).items():
            if "pageToken" in method.get("parameters", {}):
                methods.add((*parents, name))
        for name, child in resource.get("resources", {}).items():
            pending.append(((*parents, name), child))
    return frozenset(methods)


def get_gcp_apis(tree: ast.AST) -> set[tuple[str, str]]:
    """Return the (service, version) pairs a file may use to create its clients."""
    apis = set()
    for scope in ast.walk(tree):
        if not isinstance(scope, (ast.ClassDef, ast.FunctionDef)):
            continue
        for node in ast.walk(scope):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"__init__", "build"}
            ):
                continue
            services = get_strings(node.args[:1])
            if not services and isinstance(scope, ast.ClassDef):
                # GCPService subclasses pass __class__.__name__ as the service
                services = {scope.name.lower()}
            # GCPService uses v1 by default
            versions = get_strings(
                node.args[1:2]
                + [k.value for k in node.keywords if k.arg == "api_version"]
            ) or {"v1"}
            apis.update((s, v) for s in services for v in versions)
    return apis


def get_call_path(node: ast.expr) -> tuple[ast.expr, tuple[str, ...]]:
    """Return (client, ("projects", "list")) for client.projects().list()."""
    path = []
    while isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        path.append(node.func.attr)
        node = node.func.value
    return node, tuple(reversed(path))


def find_gcp_single_page_calls(tree: ast.AST) -> list[Finding]:
    """Return the paged methods that a file calls without their _next method."""
    paged = set()
    for service, version in get_gcp_apis(tree):
        paged |= get_gcp_paged_methods(service, version)

    # Resources kept in a variable, such as functions = client.projects().functions()
    variables = defaultdict(set)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            variables[node.targets[0].id].add(get_call_path(node.value)[1])

    calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            base, path = get_call_path(node)
            calls.add((path, node.lineno))
            if isinstance(base, ast.Name):
                calls.update((p + path, node.lineno) for p in variables[base.id])

    paths = {path for path, _ in calls}
    return [
        (".".join(path), line)
        for path, line in calls
        if path in paged and (*path[:-1], f"{path[-1]}_next") not in paths
    ]


def get_request_page_fields(module: str, name: str) -> set[str]:
    """Return the fields that select a page in an SDK request model."""
    try:
        model = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError):
        return set()
    fields = getattr(model, "attribute_map", None) or model.__init__.__annotations__
    return REQUEST_PAGE_FIELDS & set(fields)


def find_single_page_requests(tree: ast.AST) -> list[Finding]:
    """Return the paged request models that a function sends without a page."""
    imports = {
        alias.asname or alias.name: (node.module, alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and (node.module or "").startswith(("alibabacloud_", "huaweicloudsdk"))
        for alias in node.names
    }
    findings = {}
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        nodes = list(ast.walk(function))
        assigned = {
            node.attr
            for node in nodes
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
        }
        if any(
            isinstance(node, ast.Attribute) and node.attr == "_iterate_pages"
            for node in nodes
        ):
            continue
        for node in nodes:
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id in imports:
                module, name = imports[node.func.id]
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in imports
            ):
                module, name = ".".join(imports[node.func.value.id]), node.func.attr
            else:
                continue
            arguments = {keyword.arg for keyword in node.keywords}
            fields = get_request_page_fields(module, name)
            if fields and None not in arguments and not fields & (arguments | assigned):
                findings[node.lineno] = name
    return [(name, line) for line, name in findings.items()]


# Rule name: providers, finder and explanation
RULES = {
    "single-page-call": (
        ("aws",),
        find_single_page_calls,
        "reads only the first page; use get_paginator() or follow the token",
    ),
    "fixed-partition": (
        ("aws",),
        find_fixed_partitions,
        "misses aws-us-gov, aws-cn and the other partitions",
    ),
    "gcp-single-page-call": (
        ("gcp",),
        find_gcp_single_page_calls,
        "reads only the first page; follow the pages with its _next method",
    ),
    "single-page-request": (
        ("alibabacloud", "huaweicloud"),
        find_single_page_requests,
        "reads only the first page; set the page field until no items are left",
    ),
}


def scan(root: Path) -> dict[tuple[str, str, str], list[int]]:
    """Return the lines of every finding by (rule, file, subject)."""
    findings = defaultdict(list)
    for path in sorted((root / PROVIDERS).rglob("*.py")):
        provider = path.relative_to(root / PROVIDERS).parts[0]
        finders = {
            rule: find
            for rule, (providers, find, _) in RULES.items()
            if provider in providers
        }
        if not finders:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        file = path.relative_to(root).as_posix()
        for rule, find in finders.items():
            for subject, line in find(tree):
                findings[(rule, file, subject)].append(line)
    return findings


def load_baseline(path: Path) -> dict[tuple[str, str, str], int]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        (rule, file, subject): count
        for rule, files in data.items()
        for file, subjects in files.items()
        for subject, count in subjects.items()
    }


def write_baseline(path: Path, findings: dict[tuple[str, str, str], list[int]]) -> None:
    data = {}
    for (rule, file, subject), lines in sorted(findings.items()):
        data.setdefault(rule, {}).setdefault(file, {})[subject] = len(lines)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=".", help="Repository root.")
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Lower the counts of fixed cases.",
    )
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    findings = scan(root)
    baseline_path = root / BASELINE
    if args.update_baseline:
        if baseline_path.exists():
            known = load_baseline(baseline_path)
            write_baseline(
                baseline_path,
                {
                    key: lines[: known[key]]
                    for key, lines in findings.items()
                    if key in known
                },
            )
        else:
            write_baseline(baseline_path, findings)

    baseline = load_baseline(baseline_path)
    errors = []
    for key in sorted(findings.keys() | baseline.keys()):
        rule, file, subject = key
        lines, allowed = findings.get(key, []), baseline.get(key, 0)
        if len(lines) > allowed:
            where = ", ".join(str(line) for line in sorted(lines))
            errors.append(
                f"{file}:{where}: [{rule}] {subject} {RULES[rule][2]} "
                f"({len(lines)} found, {allowed} in the baseline)"
            )
        elif len(lines) < allowed:
            errors.append(
                f"{file}: [{rule}] {subject} has {len(lines)} cases and the "
                f"baseline allows {allowed}; run with --update-baseline"
            )

    print("\n".join(errors) or "No new cases found.")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
