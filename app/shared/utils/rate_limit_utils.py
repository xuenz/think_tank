"""
工具模块，负责提供 rate limit 相关的辅助能力。
"""
# app/shared/utils/rate_limit_utils.py
import threading
import time
from collections import deque
from typing import Deque
from app.shared.runtime.logger import logger  # 复用项目全局logger

_GLOBAL_REQUEST_TIMES: Deque[float] = deque()
_RATE_LIMIT_LOCK = threading.Lock()


def apply_api_rate_limit(
        max_requests: int = 500,
        window_seconds: int = 60
) -> None:
    """
    通用滑动窗口API速率限制器（线程安全，抽离为公共工具）
    核心逻辑：维护请求时间戳双端队列，窗口内请求数超上限则释放锁后等待并重试，防止触发第三方API限流
    :param max_requests: 速率限制窗口内的最大允许请求次数
    :param window_seconds: 速率限制滑动窗口时长，默认60秒（1分钟）
    :return: None，超出限制时会阻塞等待
    """
    while True:
        with _RATE_LIMIT_LOCK:
            current_time = time.time()
            # 1. 清理滑动窗口外的过期请求时间戳，保证队列仅存窗口内的请求
            while _GLOBAL_REQUEST_TIMES and current_time - _GLOBAL_REQUEST_TIMES[0] >= window_seconds:
                _GLOBAL_REQUEST_TIMES.popleft()
            # 2. 窗口内未达上限，直接登记时间戳并退出
            if len(_GLOBAL_REQUEST_TIMES) < max_requests:
                _GLOBAL_REQUEST_TIMES.append(current_time)
                request_count = len(_GLOBAL_REQUEST_TIMES)
                break
            # 3. 达上限时仅在锁内计算等待时长，释放锁后再 sleep
            sleep_duration = window_seconds - (current_time - _GLOBAL_REQUEST_TIMES[0])
        if sleep_duration > 0:
            logger.debug(f"触发API速率限制，窗口{window_seconds}秒内最多{max_requests}次，需等待：{sleep_duration:.2f} 秒")
            time.sleep(sleep_duration)
    logger.debug(f"API请求时间戳已记录，当前{window_seconds}秒窗口内请求数：{request_count}")
