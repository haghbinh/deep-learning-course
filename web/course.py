"""Course details shared by the website hook (hooks.py) and the PDF maker
(make_pdfs.py). Change them here only."""

import re
from pathlib import Path

COURSE_TITLE = "یادگیری عمیق"
COURSE_SUBTITLE = "جزوه‌های درس"
INSTRUCTOR = "دکتر حسین حق‌بین"
UNIVERSITY = "دانشگاه خلیج فارس"
BOOK = "بر پایهٔ کتاب Understanding Deep Learning نوشتهٔ Simon J. D. Prince"
SITE_URL = "haghbinh.github.io/deep-learning-course"


def readme_topics(readme="README.md"):
    """{'Chapter 10/Sec 10-1.md': 'topic', ...} from the section tables in README.md.

    Each table row starts with a link to the section page; the next cell is its topic.
    """
    topics = {}
    try:
        lines = Path(readme).read_text(encoding="utf-8").splitlines()
    except OSError:
        return topics
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        m = re.search(r"(Chapter%20\d+/Sec%20[\w-]+)\.(?:html|md)", cells[0])
        if m:
            topics[m.group(1).replace("%20", " ") + ".md"] = cells[1]
    return topics
