import pytest

import acceptance


@pytest.mark.parametrize("name", list(acceptance.CASES))
def test_case(name):
    assert acceptance.CASES[name]()["passed"]
