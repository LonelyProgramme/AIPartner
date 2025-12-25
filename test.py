# test.py
import torch
import os
from pathlib import Path
from indextts.infer_v2 import IndexTTS2  # 修正模块导入路径

# 检查并设置设备（优先使用GPU）
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 初始化模型（请确保 model_dir 正确）
model = IndexTTS2(
    model_dir="./checkpoints",  # 模型所在目录
    device=device
)

# 配置合成参数
text_to_speak = '''那些不喜欢的日子，
不是生命的锈迹，而是你为自己淬炼的剑。
你用它们换来的，不是铜臭，是自由的燃料。
这不是背叛梦想，而是为梦想修筑最坚实的护城河。
关键在于，你始终知道：
哪一片土壤是你要扎根的，
而哪一片，只是你借来淋雨的云。'''

# 设置参考音频文件路径（桑多涅.mp3）
prompts_dir = Path(__file__).parent / "prompts"
reference_audio = str(prompts_dir / "何建芳.mp3")

# 检查参考音频文件是否存在
if not os.path.exists(reference_audio):
    print(f"❌ 错误: 参考音频文件不存在: {reference_audio}")
    print("请确保桑多涅.mp3文件存在于prompts目录中")
    exit(1)

print(f"✅ 使用参考音频: {reference_audio}")

# 合成语音
print("正在合成语音...")
audio_data = model.infer(
    spk_audio_prompt=reference_audio,
    text=text_to_speak,
    output_path="output_sanduonie.wav"
)

# 保存音频文件
import soundfile as sf
output_path = "output_sanduonie.wav"
full_output_path = os.path.abspath(output_path)

if isinstance(audio_data, str) and os.path.exists(audio_data):
    full_audio_path = os.path.abspath(audio_data)
    print(f"✅ 语音合成完成，音频文件: {full_audio_path}")
elif audio_data is not None:
    sf.write(output_path, audio_data, 24000)
    print(f"✅ 语音合成完成，已保存至: {full_output_path}")
else:
    print(f"✅ 语音合成完成，请检查输出文件: {full_output_path}")