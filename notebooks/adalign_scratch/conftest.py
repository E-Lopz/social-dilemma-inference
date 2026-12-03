"""While the AdAlign assignment is in progress, an unwritten TODO skips its tests.

So a failure in ``test_adalign_tabular.py`` always means "written but wrong". Delete this
file once nothing is skipped: from then on, a ``NotImplementedError`` is a bug.
"""

import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except NotImplementedError as todo:
        if item.path.name != "test_adalign_tabular.py":
            raise
        pytest.skip(f"TODO {todo}")
