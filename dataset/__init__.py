# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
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

"""
数据集模块
提供各种数据集的迭代器实现
"""
from .base import DatasetIterator
from .gaia_iterator import GAIAIterator
from .bc_iterator import BCIterator

__all__ = ['DatasetIterator', 'GAIAIterator', 'BCIterator']
