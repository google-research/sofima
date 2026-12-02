# coding=utf-8
# Copyright 2022 The Google Research Authors.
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
"""Configuration for SOFIMA flow pipelines.

As implemented, these are reasonable defaults for aligning 2d sections e.g. EM
data. For 3d data, the default values will likely need to be adjusted.
"""

import dataclasses
from typing import Any

from connectomics.common import utils
from connectomics.volume import subvolume_processor
import dataclasses_json
from sofima.processor import flow
from sofima.processor.defaults import em_2d


@dataclasses.dataclass(frozen=True)
class EstimateFlowStage(dataclasses_json.DataClassJsonMixin):
  config: flow.EstimateFlow.Config
  processing: subvolume_processor.ProcessingConfig
  schedule_batch_size: int
  ignore_existing: bool
  delete_existing: bool
  corner_whitelist: set[list[int]]


@dataclasses.dataclass(frozen=True)
class FlowPipeline(dataclasses_json.DataClassJsonMixin):
  """Configuration for end-to-end SOFIMA flow estimation."""

  estimate_flow: EstimateFlowStage
  reconcile_flows: flow.ReconcileAndFilterFlows.Config
  estimate_missing_flow: flow.EstimateMissingFlow.Config
  reconcile_missing_flows: flow.ReconcileAndFilterFlows.Config


def default_em_2d(
    overrides: dict[str, Any] | None = None,
) -> FlowPipeline:
  """Default flow pipeline configuration for EM 2D data."""

  ef_stage = overrides.get('estimate_flow') if overrides else None
  ef_overrides = (
      ef_stage.get('config')
      if isinstance(ef_stage, dict) and isinstance(ef_stage.get('config'), dict)
      else None
  )
  emf_ov = overrides.get('estimate_missing_flow') if overrides else None
  emf_overrides = emf_ov if isinstance(emf_ov, dict) else None
  estimate_flow_config = em_2d.estimate_flow_config(ef_overrides)
  estimate_missing_flow_config = em_2d.estimate_missing_flow_config(
      emf_overrides
  )
  config = FlowPipeline(
      estimate_flow=EstimateFlowStage(
          config=estimate_flow_config,
          processing=subvolume_processor.ProcessingConfig(
              overlap=[160, 160, estimate_flow_config.z_stride],
              subvolume_size=[3200, 3200, 128],
          ),
          schedule_batch_size=16384,
          corner_whitelist=set(),
          ignore_existing=False,
          delete_existing=False,
      ),
      reconcile_flows=em_2d.reconcile_flows_config(),
      estimate_missing_flow=estimate_missing_flow_config,
      reconcile_missing_flows=em_2d.reconcile_missing_flows_config(),
  )
  if overrides is not None:
    config = utils.update_dataclass(config, overrides)
  return config


subvolume_processor.register_default_config(
    subvolume_processor.DefaultConfigType.EM_2D,
    FlowPipeline,
    default_em_2d,
)
