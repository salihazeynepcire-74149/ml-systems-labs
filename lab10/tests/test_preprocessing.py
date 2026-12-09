import pytest
import torch
from fastapi import HTTPException
from app import preprocess_image


def test_output_shape():
    result = preprocess_image([[0.0] * 28 for _ in range(28)])
    assert result.shape == (1, 1, 28, 28)


def test_output_dtype():
    result = preprocess_image([[0.0] * 28 for _ in range(28)])
    assert result.dtype == torch.float32


def test_valid_range():
    result = preprocess_image([[-1.0, 1.0] * 14 for _ in range(28)])
    assert result.min().item() == -1.0
    assert result.max().item() == 1.0


def test_invalid_shape():
    with pytest.raises(HTTPException):
        preprocess_image([[0.0] * 20 for _ in range(20)])


def test_non_finite_values():
    with pytest.raises(HTTPException):
        preprocess_image([[float("nan")] * 28 for _ in range(28)])
