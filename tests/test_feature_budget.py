"""The feature budget (``max_features``) of forward selection.

The budget counts the accepted candidates: every aggregate, value share and power
counts as one feature, also when several of them come from one lake column.
"""
import pytest

from matryoshka.config import ConfigValidationError, DiscoveryConfig
from matryoshka.selection.algorithms.greedy import _budget_reached


def test_no_budget_is_never_reached():
    assert not _budget_reached([], None)
    assert not _budget_reached(['3_0_1', '3_0_2', '4_0_1'], None)


def test_budget_counts_every_accepted_feature():
    assert not _budget_reached(['3_0_1'], 2)
    assert _budget_reached(['3_0_1', '4_0_1'], 2)
    assert _budget_reached(['3_0_1', '4_0_1', '5_0_1'], 2)


def test_aggregates_of_one_column_count_separately():
    # '3_0_1' and '3_0_2' are two aggregates of column 'abv' of table 3: two features
    assert _budget_reached(['3_0_1', '3_0_2'], 2)


def forward_selection_config(**params) -> DiscoveryConfig:
    return DiscoveryConfig(
        task='regression',
        ranking='passthrough',
        strategy='ForwardSelection',
        model='RegressionQR',
        params={'metric': 'conditional_gcv', 'tol': 0.05, **params},
    )


def test_config_accepts_a_positive_budget():
    assert forward_selection_config(max_features=6).params['max_features'] == 6


@pytest.mark.parametrize('value', [0, -1, 2.5, '6'])
def test_config_rejects_invalid_budgets(value):
    with pytest.raises(ConfigValidationError):
        forward_selection_config(max_features=value)


def test_augmenter_passes_the_budget_and_omits_it_when_unset():
    from matryoshka.api import Augmenter

    class FakeIndex:
        name = 'fake'

    assert 'max_features' not in Augmenter(FakeIndex(), task='regression').discovery_config().params
    augmenter = Augmenter(FakeIndex(), task='regression', max_features=6)
    assert augmenter.discovery_config().params['max_features'] == 6
    assert augmenter.discovery_config().params['tol'] == augmenter.tol  # the tolerance stays on


@pytest.mark.parametrize('value', [0, -3, True, 2.0])
def test_augmenter_rejects_invalid_budgets(value):
    from matryoshka.api import Augmenter

    class FakeIndex:
        name = 'fake'

    with pytest.raises(ValueError):
        Augmenter(FakeIndex(), task='regression', max_features=value)
