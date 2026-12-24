import datetime

import pytz
from dateutil import parser

from prowler.lib.check.models import Check, Check_Report_AWS
from prowler.providers.aws.services.iam.iam_client import iam_client

maximum_access_days = 1


class iam_avoid_root_usage(Check):
    def execute(self) -> Check_Report_AWS:
        findings = []
        response = iam_client.credential_report

        for user in response:
            if user["user"] == "<root_account>":
                report = Check_Report_AWS(metadata=self.metadata(), resource=user)
                report.region = iam_client.region
                report.resource_id = user["user"]
                report.resource_arn = user["arn"]
                last_used_dates = [
                    last_used
                    for last_used in (
                        user["password_last_used"],
                        user["access_key_1_last_used_date"],
                        user["access_key_2_last_used_date"],
                    )
                    if last_used not in ("no_information", "N/A")
                ]
                if last_used_dates:
                    # The most recent use counts, whichever credential it was
                    days_since_accessed = min(
                        (datetime.datetime.now(pytz.utc) - parser.parse(last_used)).days
                        for last_used in last_used_dates
                    )
                    if maximum_access_days >= days_since_accessed:
                        report.status = "FAIL"
                        report.status_extended = f"Root user in the account was last accessed {days_since_accessed} days ago."
                    else:
                        report.status = "PASS"
                        report.status_extended = f"Root user in the account wasn't accessed in the last {maximum_access_days} days."
                else:
                    report.status = "PASS"
                    report.status_extended = f"Root user in the account wasn't accessed in the last {maximum_access_days} days."
                findings.append(report)

        return findings
