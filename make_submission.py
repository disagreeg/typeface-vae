"""Build the upload package in submission/ (course naming: ML2_project28_<Surname1>_<Surname2>).

    python make_submission.py [--tectonic PATH]

  ML2_project28_Martirosyan_Mkrtchyan.pdf          the report (compiled from report/main.tex)
  ML2_project28_Martirosyan_Mkrtchyan_source.zip   LaTeX source: main.tex, refs.bib, figures, tables
  ML2_project28_Martirosyan_Mkrtchyan_code.zip     the code, README and requirements.txt (git HEAD, no data, no docs/)
  ML2_project28_Martirosyan_Mkrtchyan_slides.pdf   the talk (from docs/)

The source zip is unpacked into a temporary folder and compiled there, so it is
checked to build on its own. Needs a LaTeX engine: Tectonic (tectonic.exe) or
latexmk with XeLaTeX/pdfLaTeX. Run report_figures.py first if results changed.
"""
import argparse
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = "ML2_project28_Martirosyan_Mkrtchyan"
OUT = ROOT / "submission"


def compile_tex(folder, tectonic):
    if tectonic:
        cmd = [tectonic, "-X", "compile", "main.tex"]
    else:
        cmd = ["latexmk", "-pdf", "-interaction=nonstopmode", "main.tex"]
    r = subprocess.run(cmd, cwd=folder, capture_output=True, text=True)
    if r.returncode != 0 or not (folder / "main.pdf").exists():
        raise SystemExit(f"LaTeX failed in {folder}:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return folder / "main.pdf"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tectonic", default=shutil.which("tectonic") or str(Path.home() / "tools/tectonic/tectonic.exe"))
    args = ap.parse_args()
    tectonic = args.tectonic if args.tectonic and Path(args.tectonic).exists() else None
    OUT.mkdir(exist_ok=True)
    rep = ROOT / "report"

    # LaTeX source zip: only what main.tex needs
    files = [rep / "main.tex", rep / "refs.bib"] + sorted((rep / "figures").glob("*.pdf")) \
        + sorted((rep / "tables").glob("*.tex"))
    src_zip = OUT / f"{NAME}_source.zip"
    with zipfile.ZipFile(src_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(rep).as_posix())
    print(f"{src_zip.name}: {len(files)} files")

    # compile from the unpacked zip, to prove it builds on its own
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(src_zip) as z:
            z.extractall(tmp)
        pdf = compile_tex(Path(tmp), tectonic)
        shutil.copy(pdf, OUT / f"{NAME}.pdf")
    print(f"{NAME}.pdf: compiled from the source zip")

    # code zip: the committed code (git HEAD), without data or checkpoints
    code_zip = OUT / f"{NAME}_code.zip"
    # docs/ (slides, talk notes) and report/ are uploaded as their own files
    subprocess.run(["git", "archive", "--format=zip", f"--prefix={NAME}_code/", "-o", str(code_zip), "HEAD",
                    "--", ".", ":(exclude)docs", ":(exclude)report"], cwd=ROOT, check=True)
    with zipfile.ZipFile(code_zip) as z:
        names = z.namelist()
    print(f"{code_zip.name}: {len(names)} entries from git HEAD")

    slides = ROOT / "docs" / f"{NAME}_slides.pdf"
    if slides.exists():
        shutil.copy(slides, OUT / slides.name)
        print(f"{slides.name}: copied")


if __name__ == "__main__":
    main()
