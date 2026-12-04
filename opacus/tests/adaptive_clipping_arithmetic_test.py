#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest
from unittest.mock import MagicMock

import torch
import torch.nn as nn
from opacus.utils.adaptive_clipping.adaptive_clipping_utils import (
    DPTensorFastGradientAdaptiveClipping,
    PrivacyEngineAdaptiveClipping,
)
from opacus.utils.fast_gradient_clipping_utils import DPTensorFastGradientClipping
from torch.utils.data import DataLoader, TensorDataset


class DPTensorAdaptiveArithmeticTest(unittest.TestCase):
    """
    Arithmetic on the loss, such as ``loss / accumulation_steps``, has to keep
    the adaptive tensor. A plain DPTensorFastGradientClipping clips with the
    current bound but never updates it.
    """

    SETTINGS = {
        "target_unclipped_quantile": 0.9,
        "min_clipbound": 0.01,
        "max_clipbound": 100.0,
        "clipbound_learning_rate": 0.5,
        "initial_noise_multiplier": 0.7,
    }

    def setUp(self):
        self.loss_per_sample = torch.tensor([1.0, 2.0, 3.0])
        self.dp_tensor = self._adaptive_tensor(self.loss_per_sample)

    def _adaptive_tensor(self, loss_per_sample):
        return DPTensorFastGradientAdaptiveClipping(
            MagicMock(), MagicMock(), loss_per_sample, "mean", **self.SETTINGS
        )

    def _assert_adaptive(self, result, expected_loss):
        self.assertIs(type(result), DPTensorFastGradientAdaptiveClipping)
        self.assertTrue(torch.allclose(result.loss_per_sample, expected_loss))
        self.assertIs(result.module, self.dp_tensor.module)
        self.assertIs(result.optimizer, self.dp_tensor.optimizer)
        self.assertEqual(result.loss_reduction, "mean")
        for name, value in self.SETTINGS.items():
            self.assertEqual(getattr(result, name), value)
        # the operand itself is left untouched
        self.assertTrue(
            torch.equal(self.dp_tensor.loss_per_sample, self.loss_per_sample)
        )

    def test_scalar_operations_keep_adaptive_tensor(self):
        loss = self.loss_per_sample
        cases = {
            "truediv": (self.dp_tensor / 2.0, loss / 2.0),
            "mul": (self.dp_tensor * 2.0, loss * 2.0),
            "rmul": (2.0 * self.dp_tensor, loss * 2.0),
            "add": (self.dp_tensor + 1.0, loss + 1.0),
            "radd": (1.0 + self.dp_tensor, loss + 1.0),
            "sub": (self.dp_tensor - 1.0, loss - 1.0),
            "rsub": (1.0 - self.dp_tensor, 1.0 - loss),
            "neg": (-self.dp_tensor, -loss),
        }
        for name, (result, expected_loss) in cases.items():
            with self.subTest(operation=name):
                self._assert_adaptive(result, expected_loss)

    def test_operations_between_adaptive_tensors(self):
        other_loss = torch.tensor([0.1, 0.2, 0.3])
        other = self._adaptive_tensor(other_loss)
        other.module, other.optimizer = self.dp_tensor.module, self.dp_tensor.optimizer

        self._assert_adaptive(self.dp_tensor + other, self.loss_per_sample + other_loss)
        self._assert_adaptive(self.dp_tensor - other, self.loss_per_sample - other_loss)

    def test_base_tensor_stays_base_tensor(self):
        dp_tensor = DPTensorFastGradientClipping(
            MagicMock(), MagicMock(), self.loss_per_sample, "mean"
        )
        for result in [dp_tensor / 2.0, 2.0 * dp_tensor, dp_tensor + 1.0, -dp_tensor]:
            self.assertIs(type(result), DPTensorFastGradientClipping)


class AdaptiveClippingScaledLossTest(unittest.TestCase):
    BATCH_SIZE = 32
    INITIAL_CLIPBOUND = 1.0

    def _train_step(self, scale_loss):
        torch.manual_seed(1)
        x = torch.randn(self.BATCH_SIZE, 8)
        y = torch.randint(0, 4, (self.BATCH_SIZE,))

        torch.manual_seed(0)
        model = nn.Linear(8, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        model, optimizer, criterion, _ = PrivacyEngineAdaptiveClipping().make_private(
            module=model,
            optimizer=optimizer,
            data_loader=DataLoader(TensorDataset(x, y), batch_size=self.BATCH_SIZE),
            criterion=nn.CrossEntropyLoss(),
            noise_multiplier=0.0,
            max_grad_norm=self.INITIAL_CLIPBOUND,
            grad_sample_mode="ghost",
            poisson_sampling=False,
            target_unclipped_quantile=0.9,
            min_clipbound=0.01,
            max_clipbound=100.0,
            clipbound_learning_rate=0.5,
        )
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        if scale_loss:
            loss = loss * 1.0
        loss.backward()
        optimizer.step()
        grad = torch.cat([p.grad.flatten() for p in model.parameters()])
        return optimizer.max_grad_norm, grad

    def test_scaled_loss_still_updates_clipbound(self):
        clipbound, grad = self._train_step(scale_loss=False)
        clipbound_scaled, grad_scaled = self._train_step(scale_loss=True)

        # the bound moves away from its initial value in both cases
        self.assertNotAlmostEqual(clipbound, self.INITIAL_CLIPBOUND, places=3)
        self.assertAlmostEqual(clipbound_scaled, clipbound, places=6)
        self.assertTrue(torch.allclose(grad_scaled, grad, atol=1e-6, rtol=1e-4))
