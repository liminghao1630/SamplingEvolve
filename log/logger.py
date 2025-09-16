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
日志系统模块
支持同时输出到文件和stdout
"""
import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


# 全局logger实例
_logger: Optional[logging.Logger] = None


def setup_logger(
    name: str = "SamplingEvolve",
    log_dir: str = "logs",
    level: int = logging.INFO,
    file_format: str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    console_format: str = '%(levelname)s - %(message)s'
) -> logging.Logger:
    """
    设置全局管理的日志系统
    
    Args:
        name: logger名称
        log_dir: 日志文件存储目录
        level: 日志级别
        file_format: 文件日志格式
        console_format: 控制台日志格式
        
    Returns:
        配置好的logger实例
    """
    global _logger
    
    # 如果已经设置过，直接返回
    if _logger is not None:
        return _logger
    
    # 创建logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 清除已有的handlers
    logger.handlers = []
    
    # 创建日志目录
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    # 文件handler - 使用时间戳命名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_handler = logging.FileHandler(
        log_path / f"sampling_evolve_{timestamp}.log",
        encoding='utf-8'
    )
    file_handler.setLevel(level)
    file_formatter = logging.Formatter(file_format)
    file_handler.setFormatter(file_formatter)
    
    # 控制台handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_formatter = logging.Formatter(console_format)
    console_handler.setFormatter(console_formatter)
    
    # 添加handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    _logger = logger
    return logger


def get_logger() -> logging.Logger:
    """
    获取全局logger实例
    如果还未初始化，则使用默认配置初始化
    
    Returns:
        logger实例
    """
    global _logger
    if _logger is None:
        _logger = setup_logger()
    return _logger
