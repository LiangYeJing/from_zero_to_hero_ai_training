import numpy as np
import pytest

from classical_nn.data.preprocessing import ForwardFillMedianImputer, StandardScaler


def test_forward_fill_uses_train_median_and_preserves_observation_mask():
    train = [
        [None, 10.0],
        [2.0, None],
        [None, 14.0],
        [6.0, 16.0],
    ]
    imputer = ForwardFillMedianImputer().fit(train, ["a", "b"])
    values, observed = imputer.transform(train)

    # Median of observed train values: a=(2,6)->4, b=(10,14,16)->14.
    assert np.allclose(imputer.medians_, [4.0, 14.0])
    assert values.tolist() == [
        [4.0, 10.0],
        [2.0, 10.0],
        [2.0, 14.0],
        [6.0, 16.0],
    ]
    assert observed.tolist() == [
        [False, True],
        [True, False],
        [False, True],
        [True, True],
    ]


def test_imputer_rejects_feature_with_no_observed_training_values():
    with pytest.raises(ValueError, match="no observed training values"):
        ForwardFillMedianImputer().fit([[None], [None]])


def test_scaler_is_train_fitted_and_round_trips():
    scaler = StandardScaler().fit([[1.0, 10.0], [3.0, 14.0]])
    transformed = scaler.transform([[5.0, 18.0]])
    assert np.allclose(transformed, [[3.0, 3.0]])
    assert np.allclose(scaler.inverse_transform(transformed), [[5.0, 18.0]])
