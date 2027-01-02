# Awaaz Project Report

This folder contains the formal written project report for Awaaz, covering the
architecture and hands-on implementation.

| File | Description |
|---|---|
| `Awaaz_Project_Report.pdf` | Final report for reading/submission (A4, 17 pages, 2 figures, 20 tables). |
| `Awaaz_Project_Report.docx` | Editable Word version with the same content. |
| `Awaaz_Project_Report.md` | Markdown source of the report text and tables. |
| `assets/architecture.png` | End-to-end architecture figure used in the report. |
| `assets/interfaces.png` | Interface and inference flow figure used in the report. |
| `build_report.py` | Generator that rebuilds the DOCX, PDF, Markdown and figures. |

## Rebuild

From the repo root:

```bash
pip install python-docx reportlab matplotlib
python docs/report/build_report.py
```

The report intentionally marks evaluation numbers, baseline training and checkpoint
links as pending until real `src.eval` artifacts exist in `results/`.
