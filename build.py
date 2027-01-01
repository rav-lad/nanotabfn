"""Turn late_signals.py (# %% cells) into late_signals.ipynb and check its syntax."""
import json, re
from pathlib import Path

here = Path(__file__).parent
src = (here / "late_signals.py").read_text(encoding="utf-8")
cells = []
for part in re.split(r"^# %%", src, flags=re.M)[1:]:
    head, body = part.split("\n", 1)
    body = body.strip("\n")
    if "[markdown]" in head:
        body = "\n".join(re.sub(r"^# ?", "", l) for l in body.split("\n"))
        cells.append({"cell_type": "markdown", "metadata": {}, "source": body})
    else:
        compile(body, "cell", "exec")
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body})
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(here / "late_signals.ipynb").write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
print(len(cells), "cells ok")
