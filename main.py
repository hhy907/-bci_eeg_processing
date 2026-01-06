"""一键运行主程序：采集→预处理→特征→分类→存储。"""
from __future__ import annotations

import importlib.util
import pathlib
import time
import os

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent


def _import(path: pathlib.Path, name: str):
	spec = importlib.util.spec_from_file_location(name, str(path))
	mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
	assert spec and spec.loader
	spec.loader.exec_module(mod)  # type: ignore[union-attr]
	return mod


device_config = _import(ROOT / "config" / "device_config.py", "device_config")
logger_mod = _import(ROOT / "utils" / "logger.py", "logger")
get_logger = getattr(logger_mod, "get_logger")
log = get_logger("bci.main")

EEGAcquirer = _import(ROOT / "core" / "data_acquisition.py", "data_acquisition").EEGAcquirer
EEGPreprocessor = _import(ROOT / "core" / "preprocessing.py", "preprocessing").EEGPreprocessor
EmotionClassifier = _import(ROOT / "core" / "emotion_classification.py", "emotion_classification").EmotionClassifier


def run_loop():
	# 使用 replay_mode=True，表示数据来自外部回放脚本 (tools/replay_deap_data.py)
	# 而不是由 EEGAcquirer 自己生成模拟数据或连接设备
	acquirer = EEGAcquirer(simulate=False, replay_mode=True)
	preprocessor = EEGPreprocessor()
	classifier = EmotionClassifier()

	acquirer.start()
	max_seconds = float(os.getenv("BCI_MAX_SECONDS", "0") or 0)
	start_time = time.time()
	
	# 缓冲区配置
	sr = device_config.SAMPLE_RATE
	WINDOW_SIZE = int(sr * 1.0)  # 1秒窗口用于特征提取
	PROCESS_INTERVAL = 0.2       # 每0.2秒处理一次
	MAX_BUFFER_SIZE = int(sr * 5.0) # 最大保留5秒数据
	
	buffer_data = np.empty((0, len(device_config.DEVICE_CHANNELS)))
	buffer_ts = np.empty((0,))
	last_process_time = time.time()

	try:
		while True:
			# 1. 获取新数据
			raw_data, ts = acquirer.get_lsl_data()
			if raw_data.size > 0:
				buffer_data = np.vstack([buffer_data, raw_data])
				buffer_ts = np.concatenate([buffer_ts, ts])
			
			# 2. 维护缓冲区大小 (防止无限增长)
			if len(buffer_data) > MAX_BUFFER_SIZE:
				buffer_data = buffer_data[-MAX_BUFFER_SIZE:]
				buffer_ts = buffer_ts[-MAX_BUFFER_SIZE:]

			# 3. 定时处理 (滑动窗口)
			now = time.time()
			if (now - last_process_time) >= PROCESS_INTERVAL:
				if len(buffer_data) >= WINDOW_SIZE:
					# 提取最新的 1秒 数据
					current_data = buffer_data[-WINDOW_SIZE:]
					current_ts = buffer_ts[-WINDOW_SIZE:]
					
					# 处理与分类
					processed = preprocessor.process(current_data)
					labels = classifier.predict(processed, current_ts)
					classifier.save_labels(labels)
					
					last_process_time = now
				else:
					# 数据还不够，等待
					pass

			# 避免空转
			time.sleep(0.01)

			if max_seconds > 0 and (time.time() - start_time) >= max_seconds:
				log.info(f"达到限定时长 {max_seconds}s，正常退出。")
				break
	except KeyboardInterrupt:
		log.info("收到中断，准备停止...")
	finally:
		acquirer.stop()


if __name__ == "__main__":
	run_loop()
