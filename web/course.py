"""Deep Learning: details of the course website. Change them here only.

The other files in web/ are the same in the four course repositories, except
figure.svg (the picture at the top of the course page).
"""

import re

from kit import ROOT, Part, Session, cells, fa, plain

KEY = "dl"
COURSE_TITLE = "یادگیری عمیق"
COURSE_EN = "Deep Learning"
DESCRIPTION = "جزوه‌های فارسی درس یادگیری عمیق، از برازش مدل تا ترنسفورمرها و شبکه‌های عصبی گرافی."
FACTS = [
    ("مقطع", "تحصیلات تکمیلی"),
    ("محتوا", "۷ فصل و ۳ پروژه"),
    ("کتاب مرجع", "Understanding Deep Learning, S. Prince"),
]
COLOR, SPARK = "#0b4c6e", "#ffc94d"
UNIT = "بخش"
ALL_PDF = "all-sessions.pdf"
LOGO = "img/pgu_logo.png"
BOOK = "بر پایهٔ کتاب Understanding Deep Learning نوشتهٔ Simon J. D. Prince"
SITE_URL = "haghbinh.github.io/deep-learning-course"
CONTENT = ["Chapter *", "img"]
# Pages that open from a link but are not in the list of sections
UNLISTED = ["Chapter 12/Sec 12-7.md", "Chapter 12/Sec 12-8.md"]
HOME_NOTES = """
## منبع و اعتبار

منبع اصلی درس، کتاب [Understanding Deep Learning](https://udlbook.github.io/udlbook/) نوشتهٔ Simon J. D. Prince (MIT Press, 2023) است. برخی شکل‌ها از این کتاب برداشته شده‌اند (حق انتشار شکل‌ها متعلق به نویسنده است و برای آموزش استفاده شده‌اند)؛ بقیهٔ شکل‌ها برای همین درس تهیه شده‌اند.
"""


def parts():
    """Chapters and sections, from the headings and tables of README.md."""
    out = []
    for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines():
        if m := re.match(r"###\s+(فصل\s+\S+)\s+—\s+(.+)", line):
            out.append(Part(m[1], m[2].strip()))
        elif m := re.match(r"\|\s*\[(.+?)\]\(.*?(Chapter%20\d+/Sec%20[\w-]+)\.(?:html|md)\)", line):
            src = m[2].replace("%20", " ") + ".md"
            topic, pdf = plain(cells(line)[1]), src.split("/")[1][:-3].replace(" ", "-") + ".pdf"
            if m[1].startswith("پروژه"):
                number = re.sub(r"\D", "", m[1])
                out[-1].sessions.append(Session(f"پروژهٔ {fa(number)}: {topic}", src, pdf))
            else:
                out[-1].sessions.append(Session(topic, src, pdf, number=fa(m[1]), unit="بخش"))
    return out
