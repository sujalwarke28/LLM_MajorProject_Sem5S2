"""Check the configured LLM provider without revealing the API key.

Usage:
    python scripts/check_llm.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import llm_provider


def main() -> int:
    status = llm_provider.provider_status()

    print()
    print("  LLM configuration")
    print(f"    provider : {status.provider}")
    print(f"    model    : {status.model or '(not set)'}")
    print(f"    status   : {'configured' if status.configured else 'not configured'}")
    print(f"    detail   : {status.reason}")
    print()

    if not status.configured:
        print("  The application runs without a provider. Research Copilot will show")
        print("  retrieved evidence and state that no answer was generated.")
        print("  See SETUP.md section 3 to enable generated answers.")
        print()
        return 0

    print("  Attempting a live call...")
    response = llm_provider.test_connection()

    if response.generated:
        print(f"    SUCCESS - the provider replied: {response.text[:60]!r}")
        if response.usage:
            print(f"    usage: {response.usage}")
        print()
        return 0

    print(f"    FAILED - {response.error}")
    print()
    print("  Troubleshooting is in SETUP.md section 6.")
    print()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
