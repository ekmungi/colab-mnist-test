"""A third model kept in its own script, to test notebooks that import code from several files.

Reads: nothing; the model's size is fixed in the class.
Writes or returns: the WideMLP model class.
Used by: notebooks/01_helpers.ipynb (helper 4 builds it beside the models of models.py) and tests/test_models.py.
"""
from models import MLP


class WideMLP(MLP):
    """The MLP with a much wider first layer (1024 units); about 0.94 million parameters."""

    def __init__(self):
        """Builds the MLP of models.py with 1024 hidden units instead of 256."""
        super().__init__(hidden=1024)
