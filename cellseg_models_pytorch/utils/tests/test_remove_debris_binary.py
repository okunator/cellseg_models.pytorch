import numpy as np

from cellseg_models_pytorch.utils import remove_debris_binary


def test_remove_debris_binary_fills_holes_and_removes_debris() -> None:
    """Fill interior holes before removing components smaller than 10 pixels."""
    mask = np.zeros((10, 10), dtype=np.uint8)
    # 5x5 object with a 3x3 interior hole (16 ring pixels + 9 hole pixels).
    mask[1:6, 1:6] = 1
    mask[2:5, 2:5] = 0
    # 2x2 debris island (4 pixels < min_size=10).
    mask[7:9, 7:9] = 1

    expected = np.zeros((10, 10), dtype=np.uint8)
    expected[1:6, 1:6] = 1

    observed = remove_debris_binary(mask)
    assert observed.dtype == np.uint8
    np.testing.assert_array_equal(observed, expected)
    assert mask[3, 3] == 0
    assert mask[7, 7] == 1


def test_remove_debris_binary_fills_holes_for_3d_input() -> None:
    """Fill interior holes on channel 1 when given a (H, W, C) mask."""
    mask = np.zeros((10, 10, 2), dtype=np.uint8)
    mask[1:6, 1:6, 1] = 1
    mask[2:5, 2:5, 1] = 0
    mask[7:9, 7:9, 1] = 1

    expected = np.zeros((10, 10), dtype=np.uint8)
    expected[1:6, 1:6] = 1

    observed = remove_debris_binary(mask)
    assert observed.dtype == np.uint8
    np.testing.assert_array_equal(observed, expected)
