import sys
import os

# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
# import os
# import sys
# sys.path.insert(0, os.path.abspath('.'))


# -- Project information -----------------------------------------------------

project = 'levin'
copyright = '2024, Robert Reischke'
author = 'Robert Reischke'


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = ['sphinx.ext.autodoc', 'numpydoc', 'sphinx.ext.autosectionlabel']
# The API page is generated from the docstrings in src/pybind11_interface.cpp, so pylevin must be
# importable: Read the Docs compiles and installs it (.readthedocs.yaml); locally, an in-place build
# (python setup.py build_ext --inplace) in the repository root is found through this path.
sys.path.insert(0, os.path.abspath(".."))
autoclass_content = 'both'  # class docstring followed by the constructor's
autodoc_member_order = 'bysource'
numpydoc_show_class_members = False
autosectionlabel_prefix_document = True
# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'sphinx_rtd_theme'
html_logo = 'levin_logo.jpeg'
html_theme_options = {
    'logo_only': True,
}

# autodoc_mock_imports = ["levin", "camb", "hmf"]


# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = []


def strip_annotations(app, what, name, obj, options, signature, return_annotation):
    """pybind11 signatures carry the types (numpy.ndarray[numpy.float64], ...) and self; the
    Parameters sections give the types, so the signatures keep only the names and defaults."""
    if not signature:
        return None
    parts, depth, current = [], 0, ""
    for character in signature[1:-1]:
        depth += (character in "[(") - (character in "])")
        if character == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += character
    parts.append(current)
    arguments = []
    for part in parts:
        argument, _, rest = part.partition(":")
        default = rest.partition("=")[2].strip()
        if argument.strip() and argument.strip() != "self":
            arguments.append(argument.strip() + (f"={default}" if default else ""))
    return "(" + ", ".join(arguments) + ")", None


def setup(app):
    app.connect("autodoc-process-signature", strip_annotations)
