"""CLI: python -m email_classifier --subject "..." --body "..."  (or pipe the body on stdin)."""

import argparse
import sys

from .classifier import classify_email
from .models import EmailInput


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify an email into one category (billing, technical, account, general).")
    parser.add_argument("--subject", default="")
    parser.add_argument("--body", help="Email body; read from stdin when omitted.")
    parser.add_argument("--sender")
    parser.add_argument("--prompt-version", help="e.g. v1; defaults to the latest in /prompts")
    args = parser.parse_args()

    body = args.body if args.body is not None else sys.stdin.read()
    email = EmailInput(subject=args.subject, body=body, sender=args.sender)
    result = classify_email(email, prompt_version=args.prompt_version)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
