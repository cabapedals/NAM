#!/usr/bin/env python3
"""Train a local, fixed-knob NAM A2 capture from paired mono PCM WAVs."""

import argparse
from importlib.metadata import PackageNotFoundError, distribution
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave


def main():
    parser = argparse.ArgumentParser(description="入出力WAVからNAM A2 Full/Liteを学習")
    parser.add_argument("input", type=Path, help="ペダルに送った元のWAV")
    parser.add_argument("output", type=Path, help="ペダルを通した録音WAV")
    parser.add_argument("--delay", type=int, required=True,
                        help="遅延サンプル数。補正済みなら0、録音が遅ければ正")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=Path("nam-a2-results"))
    parser.add_argument("--accelerator", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs は1以上を指定してください")

    dry, wet = [path.expanduser().resolve() for path in (args.input, args.output)]
    if dry == wet:
        parser.error("入力と出力に別々のWAVを指定してください")

    wav_info = []
    for path in (dry, wet):
        try:
            with wave.open(str(path), "rb") as audio:
                if audio.getnchannels() != 1 or audio.getsampwidth() not in (2, 3):
                    parser.error(f"モノラル・16または24 bit PCM WAVが必要です: {path}")
                wav_info.append((audio.getframerate(), audio.getnframes()))
        except (OSError, EOFError, wave.Error) as error:
            parser.error(f"WAVを読み込めません: {path} ({error})")
    if wav_info[0] != wav_info[1]:
        parser.error("入力と出力のサンプルレートとサンプル数を揃えてください")

    rate, frames = wav_info[0]
    aligned_frames = frames - abs(args.delay)
    if aligned_frames < max(3 * rate, 40_000):
        parser.error("遅延補正後に学習・検証に使える長さが足りません")

    try:
        trainer = distribution("neural-amp-modeler")
    except PackageNotFoundError:
        parser.error("nam-local環境で python -m pip install neural-amp-modeler を実行してください")
    model_path = trainer.locate_file("nam/train/_resources/config_model_packed.json")
    cli = Path(sys.executable).with_name("nam-full")
    if not model_path.is_file() or not cli.is_file():
        parser.error("A2対応版のTrainerが必要です。python -m pip install -U neural-amp-modeler を実行してください")

    validation_seconds = min(9.0, aligned_frames / rate * 0.2)
    data_config = {
        "train": {"stop_seconds": -validation_seconds - 0.15, "ny": 8192},
        "validation": {"start_seconds": -validation_seconds, "ny": None,
                       "require_input_pre_silence": None},
        "common": {"x_path": str(dry), "y_path": str(wet), "delay": args.delay},
    }
    learning_config = {
        "train_dataloader": {"batch_size": 16, "shuffle": True, "num_workers": 0},
        "val_dataloader": {},
        "trainer": {"accelerator": args.accelerator, "devices": 1, "max_epochs": args.epochs},
        "trainer_fit_kwargs": {},
    }
    parent = args.out_dir.expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="a2-", dir=parent))
    print(f"保存先 {run}", flush=True)
    print(f"{rate} Hz、遅延 {args.delay:+d} サンプル、検証は末尾 {validation_seconds:.2f} 秒", flush=True)

    with tempfile.TemporaryDirectory(prefix="nam-a2-config-") as config_dir:
        data_path = Path(config_dir) / "data.json"
        learning_path = Path(config_dir) / "learning.json"
        for path, config in ((data_path, data_config), (learning_path, learning_config)):
            path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        environment = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=config_dir)
        result = subprocess.run([cli, data_path, model_path, learning_path, run, "--no-plots"],
                                env=environment)
        if result.returncode:
            return result.returncode

    models = list(run.rglob("model.nam"))
    if len(models) != 1:
        sys.exit(f"学習後の model.nam を確認できませんでした: {run}")
    print(f"生成完了 {models[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

