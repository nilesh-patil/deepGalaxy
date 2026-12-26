"""Sphinx configuration of the project website.

    pixi run --manifest-path docs/pixi.toml html
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

project = "deepGalaxy"
author = "nilesh-patil"
copyright = "nilesh-patil"
html_title = "deepGalaxy"
language = "en"

extensions = [
    "myst_parser",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_gallery.gen_gallery",
]
exclude_patterns = ["_build", ".pixi", "pixi.*", "gallery/**/*.ipynb", "gallery/**/*.py", "gallery/**/*.md5", "gallery/**/*.zip"]

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath", "attrs_inline", "attrs_block"]
myst_heading_anchors = 4
copybutton_prompt_text = r">>> |\$ "
copybutton_prompt_is_regexp = True

sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "gallery",
    "filename_pattern": r"/plot_",
    "within_subsection_order": "FileNameSortKey",
    "download_all_examples": False,
    "remove_config_comments": True,
    "show_memory": False,
    "show_signature": False,
    "min_reported_time": 1e9,
    "copyfile_regex": r".*\.rst",
    "image_scrapers": ("matplotlib",),
    "matplotlib_animations": False,
    "abort_on_example_error": True,
}

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["css/site.css"]
html_favicon = "_static/logo.svg"
html_baseurl = "https://www.nilesh42.science/deepGalaxy/"
html_show_sourcelink = False
html_copy_source = False
html_last_updated_fmt = None
html_context = {
    "github_user": "nilesh-patil",
    "github_repo": "deepGalaxy",
    "github_version": "master",
    "doc_path": "docs",
    "default_mode": "auto",
}
html_theme_options = {
    "logo": {"text": "deepGalaxy", "image_light": "_static/logo.svg", "image_dark": "_static/logo.svg"},
    "github_url": "https://github.com/nilesh-patil/deepGalaxy",
    "navbar_align": "left",
    "header_links_before_dropdown": 6,
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "use_edit_page_button": True,
    "footer_start": ["copyright"],
    "footer_end": ["theme-version"],
    "pygments_light_style": "tango",
    "pygments_dark_style": "github-dark",
    "secondary_sidebar_items": {
        "getting-started/**": ["page-toc", "edit-this-page"],
        "guide/**": ["page-toc", "edit-this-page"],
        "reference/**": ["page-toc", "edit-this-page"],
        "gallery/**": ["page-toc", "sg_download_links"],  # these pages have no source file on GitHub
    },
}
html_sidebars = {"index": []}
