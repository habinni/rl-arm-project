"""common.EpisodeLogger에 열을 몇 개 더 붙이는 기록 도구 (B 담당)

experiments/common.py(C 담당)는 고치지 않고, 같은 9개 열 뒤에 B 스크립트만의 열을 덧붙인다.
앞 9개 열의 이름·순서·형식은 EpisodeLogger와 완전히 같으므로 summarize.py가 그대로 읽는다.

  logger = EpisodeLoggerPlus(path, ["q_max"])
  logger.log(episode, length, ret, success, eps, evaluation, extra=[q_max])
"""
import csv
import os
import time

from common import COLUMNS, EpisodeLogger


class _AppendWriter:
    """csv writer를 감싸서, 한 줄을 쓸 때 덧붙일 값을 뒤에 붙인다"""

    def __init__(self, writer, values):
        self.writer, self.values = writer, values

    def writerow(self, row):
        self.writer.writerow(list(row) + self.values)


class EpisodeLoggerPlus(EpisodeLogger):
    def __init__(self, path, extra_columns):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self.start = time.time()
        self.file = open(path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.extra_columns = list(extra_columns)
        self.writer.writerow(COLUMNS + self.extra_columns)

    def log(self, episode, length, ret, success=None, eps=None, evaluation=None, extra=None):
        """extra: extra_columns 순서대로 값 목록. None인 값은 빈칸"""
        extra = list(extra) if extra is not None else [None] * len(self.extra_columns)
        values = ["" if v is None else v for v in extra]
        real = self.writer
        self.writer = _AppendWriter(real, values)       # 부모 log가 쓰는 한 줄 뒤에 값을 붙인다
        try:
            super().log(episode, length, ret, success, eps, evaluation)
        finally:
            self.writer = real
