def slug(title):
    """The anchor that Jupyter gives to a heading, so that links work in the notebooks and in the documentation."""
    return title.replace(" ", "-")
