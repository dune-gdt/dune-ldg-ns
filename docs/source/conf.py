import shutil
import sys
from pathlib import Path

from trame_vtk.tools.vtksz2html import embed_data_to_viewer_file

this_dir = Path(__file__).resolve().parent
repo_root = this_dir.parent.parent

sys.path.insert(0, str(this_dir / "_ext"))

# Sphinx only reads files below this directory.
(this_dir / "notebooks").mkdir(exist_ok=True)
for notebook in (repo_root / "notebooks").glob("*.ipynb"):
    shutil.copy2(notebook, this_dir / "notebooks")

# The interactive 3D scenes, see notebooks/interactive.py. The pages are copied as they are.
html_extra_path = ["_extra"]
scenes = this_dir / "_extra" / "notebooks" / "scenes"
scenes.mkdir(parents=True, exist_ok=True)
for scene in (repo_root / "notebooks" / "scenes").glob("*.vtksz"):
    embed_data_to_viewer_file(
        scene.read_bytes(), scenes / scene.with_suffix(".html").name
    )

project = "dune-ldg-ns"

extensions = ["myst_nb", "sphinx.ext.mathjax"]
myst_enable_extensions = ["amsmath", "dollarmath"]
myst_heading_anchors = 3

myst_heading_slug_func = "jupyter_anchors.slug"

# Running the notebooks takes hours and needs the solver. The pages show the results stored in them.
nb_execution_mode = "off"

html_theme = "furo"
html_title = project
html_show_copyright = False
html_last_updated_fmt = "%b %d, %Y"
html_theme_options = {
    "source_repository": "https://github.com/dune-gdt/dune-ldg-ns/",
    "source_branch": "main",
    "source_directory": "docs/source/",
    "top_of_page_buttons": [],
}
