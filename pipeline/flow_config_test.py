# coding=utf-8
# Copyright 2025 The Google Research Authors.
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

from absl.testing import absltest
from connectomics.common import utils
from connectomics.volume import subvolume_processor
from sofima.pipeline import flow_config
from sofima.processor.defaults import em_2d


def _expected_default_em_2d(overrides=None) -> flow_config.FlowPipeline:
  default_config = flow_config.FlowPipeline.from_dict({
      'estimate_flow': {
          'config': em_2d.estimate_flow_config(),
          'processing': {
              'overlap': [160, 160, 1],
              'subvolume_size': [3200, 3200, 128],
          },
          'schedule_batch_size': 16384,
          'corner_whitelist': set(),
          'ignore_existing': False,
          'delete_existing': False,
      },
      'reconcile_flows': em_2d.reconcile_flows_config(),
      'estimate_missing_flow': em_2d.estimate_missing_flow_config(),
      'reconcile_missing_flows': em_2d.reconcile_flows_config({
          'multi_section': True,
          'max_magnitude': 0,
          'max_deviation': 10,
          'max_gradient': 10,
          'min_patch_size': 400,
          'base_delta_z': 1,
      }),
  })
  if overrides is not None:
    default_config = utils.update_dataclass(default_config, overrides)
  return default_config


class FlowConfigTest(absltest.TestCase):

  def test_default_em_2d(self):
    config = subvolume_processor.default_config(
        flow_config.FlowPipeline,
        subvolume_processor.DefaultConfigType.EM_2D,
    )
    self.assertEqual(config, _expected_default_em_2d())
    self.assertEqual(config.estimate_flow.config.max_shift, 80)
    self.assertEqual(config.estimate_flow.config.batch_size, 4096)
    self.assertIsNotNone(config.estimate_missing_flow)
    self.assertEqual(config.estimate_missing_flow.max_shift, 80)
    self.assertEqual(config.estimate_missing_flow.batch_size, 4096)

  def test_default_em_2d_z_stride_updates_overlap(self):
    config = subvolume_processor.default_config(
        flow_config.FlowPipeline,
        subvolume_processor.DefaultConfigType.EM_2D,
        {
            'estimate_flow': {
                'config': {'z_stride': 12321},
                'processing': {
                    'subvolume_size': [1000, 1000, 1],
                },
            }
        },
    )
    self.assertEqual(
        config,
        _expected_default_em_2d({
            'estimate_flow': {
                'config': {'z_stride': 12321},
                'processing': {
                    'overlap': [160, 160, 12321],
                    'subvolume_size': [1000, 1000, 1],
                },
            },
        }),
    )

  def test_default_em_2d_scales_max_shift_with_patch_and_search_radius(self):
    scaled_cfg = subvolume_processor.default_config(
        flow_config.FlowPipeline,
        subvolume_processor.DefaultConfigType.EM_2D,
        {
            'estimate_flow': {'config': {'patch_size': 320}},
            'estimate_missing_flow': {'patch_size': 160, 'search_radius': 40},
        },
    )
    self.assertEqual(scaled_cfg.estimate_flow.config.max_shift, 160)
    self.assertEqual(scaled_cfg.estimate_flow.config.batch_size, 4096)
    self.assertIsNotNone(scaled_cfg.estimate_missing_flow)
    self.assertEqual(scaled_cfg.estimate_missing_flow.max_shift, 120)
    self.assertEqual(scaled_cfg.estimate_missing_flow.batch_size, 1024)

  def test_default_em_2d_respects_explicit_max_shift_overrides(self):
    explicit_pipe = subvolume_processor.default_config(
        flow_config.FlowPipeline,
        subvolume_processor.DefaultConfigType.EM_2D,
        {
            'estimate_flow': {'config': {'max_shift': None}},
            'estimate_missing_flow': {'max_shift': 64, 'batch_size': 512},
        },
    )
    self.assertIsNone(explicit_pipe.estimate_flow.config.max_shift)
    self.assertEqual(explicit_pipe.estimate_flow.config.batch_size, 1024)
    self.assertIsNotNone(explicit_pipe.estimate_missing_flow)
    self.assertEqual(explicit_pipe.estimate_missing_flow.max_shift, 64)
    self.assertEqual(explicit_pipe.estimate_missing_flow.batch_size, 512)

  def test_em_2d_config_helpers_respect_explicit_max_shift(self):
    explicit_cfg = em_2d.estimate_flow_config(
        {'patch_size': 320, 'max_shift': 40, 'batch_size': 256}
    )
    explicit_none_emf = em_2d.estimate_missing_flow_config(
        {'patch_size': 160, 'search_radius': 40, 'max_shift': None}
    )
    self.assertEqual(explicit_cfg.max_shift, 40)
    self.assertEqual(explicit_cfg.batch_size, 256)
    self.assertIsNone(explicit_none_emf.max_shift)
    self.assertEqual(explicit_none_emf.batch_size, 1024)


if __name__ == '__main__':
  absltest.main()
