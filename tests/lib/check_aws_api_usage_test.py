import ast
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "check_aws_api_usage.py"
SERVICE = """
class IAM(AWSService):
    def _list(self):
        {body}
"""


def load_guard_module():
    spec = spec_from_file_location("check_aws_api_usage", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None

    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = load_guard_module()


def write_service(root, body):
    path = root / guard.PROVIDERS / "aws" / "services" / "iam" / "iam_service.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(SERVICE.format(body=body))
    (root / "scripts").mkdir(exist_ok=True)


@pytest.mark.parametrize(
    "body, expected",
    [
        # Operation with a botocore paginator
        ("self.client.list_roles()", 1),
        ("self.client.list_roles(Marker=marker)", 0),
        ("self.client.list_roles(**kwargs)", 0),
        ("self.client.get_paginator('list_roles')", 0),
        # Paged operation without a botocore paginator
        ("self.client.get_service_last_accessed_details(JobId=job)", 1),
        # Operation without pages
        ("self.client.get_role(RoleName=name)", 0),
        # Other ways to name the service of a client
        ("session.client('sns').list_topics()", 1),
        ("session.client(service_name='sns').list_topics()", 1),
        ("from boto3 import client; client('sns').list_topics()", 1),
        ("client('sns').list_topics()", 0),
        # Services that share an operation name with different tokens
        ("s.client('organizations'); self.client.list_policies(Marker=m)", 0),
        ("s.client('organizations'); self.client.list_policies(NextToken=t)", 0),
        # Fixed partition
        (r"return r'\Aarn:aws:iam::'", 1),
        ("return 'arn:aws:iam::aws:policy/ReadOnlyAccess'", 1),
        ("return f'arn:{partition}:iam::aws:policy/ReadOnlyAccess'", 0),
        ("'''Example: arn:aws:iam::aws:policy/ReadOnlyAccess'''", 0),
        ("pass; 'arn:aws:iam::aws:policy/ReadOnlyAccess'", 1),
    ],
)
def test_scan(tmp_path, body, expected):
    write_service(tmp_path, body)

    assert sum(len(lines) for lines in guard.scan(tmp_path).values()) == expected


def test_baseline_accepts_known_cases_and_only_shrinks(tmp_path, capsys):
    write_service(tmp_path, "self.client.list_roles()")
    assert guard.main([str(tmp_path)]) == 1
    assert "iam_service.py:4: [single-page-call] list_roles" in capsys.readouterr().out

    assert guard.main([str(tmp_path), "--update-baseline"]) == 0
    assert guard.main([str(tmp_path)]) == 0

    write_service(tmp_path, "self.client.list_roles(); self.client.list_roles()")
    assert guard.main([str(tmp_path)]) == 1
    # Updating never accepts more cases
    assert guard.main([str(tmp_path), "--update-baseline"]) == 1
    assert guard.main([str(tmp_path)]) == 1

    write_service(tmp_path, "self.client.list_roles(Marker=marker)")
    assert guard.main([str(tmp_path)]) == 1
    assert "--update-baseline" in capsys.readouterr().out
    assert guard.main([str(tmp_path), "--update-baseline"]) == 0
    assert guard.main([str(tmp_path)]) == 0


def test_repository_baseline_is_sorted():
    baseline = json.loads(
        (SCRIPT_PATH.parent / "aws_api_usage_baseline.json").read_text()
    )

    for files in baseline.values():
        assert list(files) == sorted(files)


GCP_SERVICE = """
class GKE(GCPService):
    def __init__(self, provider):
        super().__init__({init})

    def _list(self):
        {body}
"""


@pytest.mark.parametrize(
    "init, body, expected",
    [
        ("'compute', provider", "self.client.zones().list(project=p)", 1),
        (
            "'compute', provider",
            "r = self.client.zones().list(project=p); self.client.zones().list_next(r, s)",
            0,
        ),
        # Resource kept in a variable
        ("'compute', provider", "z = self.client.zones(); z.list(project=p)", 1),
        (
            "'compute', provider",
            "z = self.client.zones(); z.list(project=p); z.list_next(r, s)",
            0,
        ),
        # Method without pages
        ("'compute', provider", "self.client.zones().get(zone=z)", 0),
        (
            "'container', provider",
            "self.client.projects().zones().clusters().list()",
            0,
        ),
        # The API version decides which methods exist
        (
            "'cloudfunctions', provider, api_version='v2'",
            "self.client.projects().locations().functions().list(parent=p)",
            1,
        ),
        # Service named after the class
        ("__class__.__name__, provider", "self.client.projects().list()", 0),
    ],
)
def test_find_gcp_single_page_calls(init, body, expected):
    tree = ast.parse(GCP_SERVICE.format(init=init, body=body))

    assert len(guard.find_gcp_single_page_calls(tree)) == expected


ALIBABA = "from alibabacloud_vpc20160428 import models as m\n"
HUAWEI = "from huaweicloudsdkvpc.v2 import ListVpcsRequest\n"


@pytest.mark.parametrize(
    "imports, body, expected",
    [
        (ALIBABA, "client.describe_vpcs(m.DescribeVpcsRequest())", 1),
        (ALIBABA, "client.describe_vpcs(m.DescribeVpcsRequest(page_number=n))", 0),
        (ALIBABA, "self._iterate_pages(f, m.DescribeVpcsRequest())", 0),
        # Request without pages
        (ALIBABA, "client.f(m.DescribeVpcAttributeRequest())", 0),
        (HUAWEI, "client.list_vpcs(ListVpcsRequest())", 1),
        (HUAWEI, "client.list_vpcs(ListVpcsRequest(limit=50))", 1),
        (HUAWEI, "r = ListVpcsRequest(); r.marker = m; client.list_vpcs(r)", 0),
        # Same name from another module
        ("", "client.list_vpcs(ListVpcsRequest())", 0),
    ],
)
def test_find_single_page_requests(imports, body, expected):
    tree = ast.parse(f"{imports}def _list(self, client):\n    {body}\n")

    assert len(guard.find_single_page_requests(tree)) == expected
