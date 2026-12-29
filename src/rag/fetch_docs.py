"""Download a curated subset of the GitLab Public Handbook into data/handbook/."""

from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

REPO_API_BASE = (
    "https://gitlab.com/api/v4/projects/"
    "gitlab-com%2Fcontent-sites%2Fhandbook/repository/files"
)
REF = "main"
HANDBOOK_PREFIX = "content/handbook/"
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "handbook"

HANDBOOK_FILES = [
    # Communication
    "content/handbook/communication/confidentiality-levels.md",
    "content/handbook/communication/chat.md",
    "content/handbook/communication/sync-vs-async-culture.md",
    # Engineering Workflow
    "content/handbook/engineering/workflow/code-review.md",
    "content/handbook/engineering/workflow/root-cause-analysis.md",
    "content/handbook/engineering/workflow/strategic-priority-codes.md",
    "content/handbook/engineering/workflow/iteration.md",
    # People & Policies
    "content/handbook/people-group/directly-responsible-individuals.md",
    "content/handbook/people-group/acceptable-use-policy.md",
    "content/handbook/people-group/time-off-and-absence/time-off-types.md",
    "content/handbook/people-group/time-off-and-absence/time-away-philosophy.md",
    # Company Culture
    "content/handbook/company/culture/gitlab-101.md",
]


def fetch_handbook_docs() -> None:
    """Download each curated Markdown file while preserving its relative folder path."""
    total_bytes = 0

    for repo_path in HANDBOOK_FILES:
        encoded_path = quote(repo_path, safe="")
        url = f"{REPO_API_BASE}/{encoded_path}/raw?ref={REF}"

        with urlopen(url, timeout=15) as response:
            content = response.read()

        relative_path = repo_path.removeprefix(HANDBOOK_PREFIX)
        dest_path = OUTPUT_DIR / relative_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(content)

        size = len(content)
        total_bytes += size
        print(f"{size:6d} bytes  {relative_path}")

    print(
        f"\nDownloaded {len(HANDBOOK_FILES)} files "
        f"({total_bytes:,} bytes total) into {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    fetch_handbook_docs()
