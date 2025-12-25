#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整的语音助手程序
整合功能：
1. Vosk语音识别
2. DeepSeek对话
3. IndexTTS2语音合成
"""

import os
import sys
import json
import time
import torch
import soundfile as sf
from pathlib import Path

# 添加项目路径
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "index-tts"))

try:
    import pyaudio
    import vosk
    from vosk import Model, KaldiRecognizer
    from DeepSeekAPIClient import DeepSeekAPIClient
    from indextts.infer_v2 import IndexTTS2
except ImportError as e:
    print(f"❌ 导入依赖失败: {e}")
    print("请安装必要的依赖:")
    print("pip install pyaudio vosk soundfile torch")
    exit(1)


class VoiceAssistant:
    """完整的语音助手类"""
    
    def __init__(self, deepseek_api_key: str, tts_model_dir: str = "./checkpoints", 
                 system_prompt: str = "你是一个有帮助的AI助手。请用中文简洁回复。"):
        """
        初始化语音助手
        
        Args:
            deepseek_api_key: DeepSeek API密钥
            tts_model_dir: IndexTTS2模型目录路径
            system_prompt: DeepSeek系统提示，用于设置AI角色
        """
        # 语音识别相关
        self.audio = None
        self.stream = None
        self.model = None
        self.recognizer = None
        self.is_listening = False
        self.is_enabled = True
        
        # DeepSeek API客户端
        self.deepseek_client = DeepSeekAPIClient(api_key=deepseek_api_key)
        self.system_prompt = system_prompt  # 保存系统提示
        
        # 对话历史管理
        self.conversation_history = []  # 存储对话历史
        self.max_history_rounds = 5     # 最大对话轮数（5轮）
        
        # TTS引擎
        self.tts_engine = None
        self.tts_model_dir = tts_model_dir
        # 使用绝对路径确保文件可访问
        prompts_dir = Path(__file__).parent.parent / "prompts"
        self.reference_audio = str(prompts_dir / "桑多涅.mp3")  # 参考音频文件
        
        # 设置默认模型路径
        self.model_path = (Path(__file__).parent.parent / "models" / "vosk" / "cn-model").resolve()
    
    def initialize(self):
        """初始化所有组件"""
        print("🚀 正在初始化语音助手...")
        
        # 1. 初始化语音识别
        if not self._initialize_speech_recognition():
            return False
        
        # 2. 初始化语音合成
        if not self._initialize_tts():
            return False
        
        print("✅ 语音助手初始化完成")
        return True
    
    def _initialize_speech_recognition(self):
        """初始化语音识别系统"""
        try:
            print(f"\n🗣️  加载语音模型:")
            print(f"   - 完整路径: {self.model_path}")
            print(f"   - 是否存在: {'是' if self.model_path.exists() else '否'}")
            
            if not self.model_path.exists():
                print("\n❌ 错误: 语音模型路径不存在")
                print("请确认以下目录存在且包含cn-model:")
                print(f"   {self.model_path.parent}")
                return False
            
            # 加载Vosk模型
            self.model = Model(str(self.model_path))
            print("✅ 语音模型加载成功")
            
            # 创建识别器，采样率16000Hz
            self.recognizer = KaldiRecognizer(self.model, 16000)
            
            # 初始化音频输入
            self.audio = pyaudio.PyAudio()
            print("✅ 语音识别初始化成功")
            return True
            
        except Exception as e:
            print(f"❌ 语音识别初始化失败: {e}")
            return False
    
    def _initialize_tts(self):
        """初始化语音合成系统"""
        try:
            print("\n🔊 正在初始化语音合成引擎...")
            tts_start_time = time.time()
            
            # 检查参考音频文件是否存在
            if not os.path.exists(self.reference_audio):
                print(f"⚠️  警告: 参考音频文件不存在: {self.reference_audio}")
                print("请确保参考音频文件存在，或修改self.reference_audio变量")
                return False
            
            # 初始化IndexTTS2引擎
            cfg_path = os.path.join(self.tts_model_dir, "config.yaml")
            self.tts_engine = IndexTTS2(cfg_path=cfg_path, model_dir=self.tts_model_dir)
            
            # 预热TTS引擎：进行一次简短的测试推理，确保所有组件都加载到内存
            print("🔥 预热TTS引擎...")
            warmup_start_time = time.time()
            try:
                # 使用简短的文本进行预热
                test_text = "你好"
                test_output = "./outputs/warmup.wav"
                os.makedirs(os.path.dirname(test_output), exist_ok=True)
                
                # 执行预热推理
                self.tts_engine.infer(
                    spk_audio_prompt=self.reference_audio,
                    text=test_text,
                    output_path=test_output,
                    max_text_tokens_per_segment=10
                )
                warmup_time = time.time() - warmup_start_time
                print(f"✅ TTS引擎预热完成 ({warmup_time:.2f}s)")
                
                # 清理预热文件
                if os.path.exists(test_output):
                    os.remove(test_output)
                    
            except Exception as e:
                print(f"⚠️  TTS引擎预热失败（不影响正常使用）: {e}")
            
            tts_elapsed_time = time.time() - tts_start_time
            print(f"✅ 语音合成引擎初始化成功 ({tts_elapsed_time:.2f}s)")
            return True
            
        except Exception as e:
            print(f"❌ 语音合成初始化失败: {e}")
            return False
    
    def start_listening(self):
        """开始监听语音输入"""
        try:
            if not self.model or not self.recognizer:
                print("❌ 请先调用initialize()方法初始化")
                return False
            
            self.stream = self.audio.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=16000,
                input=True,
                frames_per_buffer=1024,
                stream_callback=self._audio_callback
            )
            self.is_listening = True
            self.is_enabled = True
            self.stream.start_stream()
            print("✅ 开始监听语音输入...")
            print("   - 请开始说话（中文）")
            print("   - 按Ctrl+C停止监听")
            return True
            
        except Exception as e:
            print(f"❌ 启动监听失败: {e}")
            return False
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """音频输入回调函数"""
        if not self.is_enabled:
            return (in_data, pyaudio.paContinue)
            
        if self.is_listening and self.recognizer:
            if self.recognizer.AcceptWaveform(in_data):
                result = json.loads(self.recognizer.Result())
                text = result.get('text', '').strip()
                if text and len(text) > 1:
                    print(f"🎤 识别到语音: {text}")
                    # 处理识别到的文本
                    self._process_recognized_text(text)
        return (in_data, pyaudio.paContinue)
    
    def _process_recognized_text(self, text):
        """处理识别到的文本"""
        try:
            print("🔄 正在发送到DeepSeek API...")
            
            # 构建消息列表（包含对话历史）
            messages = []
            
            # 添加系统提示
            messages.append({"role": "system", "content": self.system_prompt})
            
            # 添加对话历史
            for history_item in self.conversation_history:
                messages.append(history_item)
            
            # 添加当前用户消息
            messages.append({"role": "user", "content": text})
            
            # 发送到DeepSeek API
            start_time = time.time()
            response = self.deepseek_client.chat_completion_with_messages(messages)
            elapsed_time = time.time() - start_time
            
            # 处理API响应
            if "extracted_reply" in response:
                ai_reply = response["extracted_reply"]
                print(f"🤖 DeepSeek回复 ({elapsed_time:.2f}s):")
                print(f"   {ai_reply}")
                print("-" * 50)
                
                # 更新对话历史
                self._update_conversation_history(text, ai_reply)
                
                # 将回复转换为语音
                self._text_to_speech(ai_reply)
                
            elif "error" in response:
                print(f"❌ API错误: {response['error']}")
            else:
                print(f"⚠️  未知响应格式: {response}")
                
        except Exception as e:
            print(f"❌ 处理文本时出错: {e}")
    
    def _update_conversation_history(self, user_message, ai_reply):
        """更新对话历史，限制最大轮数"""
        # 添加用户消息和AI回复到历史
        self.conversation_history.append({"role": "user", "content": user_message})
        self.conversation_history.append({"role": "assistant", "content": ai_reply})
        
        # 限制历史轮数（每轮包含用户消息和AI回复，所以最大消息数是轮数*2）
        max_messages = self.max_history_rounds * 2
        if len(self.conversation_history) > max_messages:
            # 保留最新的消息，删除最旧的消息
            self.conversation_history = self.conversation_history[-max_messages:]
            
        print(f"💬 对话历史已更新（当前轮数: {len(self.conversation_history)//2}）")
    
    def _text_to_speech(self, text):
        """将文本转换为语音"""
        try:
            print("🔊 正在合成语音回复...")
            
            # 生成输出文件名
            timestamp = int(time.time())
            output_path = f"./outputs/response_{timestamp}.wav"
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # 使用IndexTTS2合成语音
            audio_array = self.tts_engine.infer(
                spk_audio_prompt=self.reference_audio,
                text=text,
                output_path=output_path,
                max_text_tokens_per_segment=500
            )
            
            # 处理合成结果
            if isinstance(audio_array, str) and os.path.exists(audio_array):
                print(f"✅ 语音合成成功！音频文件: {audio_array}")
                audio_file = audio_array
            elif audio_array is not None:
                sf.write(output_path, audio_array, 24000)
                print(f"✅ 语音合成成功！音频文件: {output_path}")
                audio_file = output_path
            else:
                print(f"✅ 语音合成成功！请检查输出文件: {output_path}")
                audio_file = output_path
            
            # 播放语音回复
            print("🎵 播放语音回复...")
            self._play_audio(audio_file)
            
        except Exception as e:
            print(f"❌ 语音合成失败: {e}")
    
    def _play_audio(self, audio_file):
        """播放音频文件，播放期间暂停语音识别"""
        try:
            # 暂停语音识别
            if self.is_enabled:
                self.is_enabled = False
                print("🔇 暂停语音识别...")
            
            # 使用playsound播放音频
            try:
                import playsound
                playsound.playsound(audio_file)
            except ImportError:
                # 如果playsound不可用，使用其他方法
                print("⚠️  playsound库未安装，使用备用播放方法")
                try:
                    import pygame
                    pygame.mixer.init()
                    pygame.mixer.music.load(audio_file)
                    pygame.mixer.music.play()
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.1)
                    pygame.mixer.quit()
                except ImportError:
                    print("⚠️  pygame库也未安装，无法播放音频")
                    print(f"   音频文件已保存到: {audio_file}")
            
            # 恢复语音识别
            self.is_enabled = True
            print("🔊 恢复语音识别...")
            
        except Exception as e:
            print(f"❌ 播放音频失败: {e}")
            # 确保恢复语音识别
            self.is_enabled = True
            print("🔊 恢复语音识别...")
    
    def stop_listening(self):
        """停止监听"""
        if self.is_listening:
            self.is_listening = False
            self.is_enabled = False
            if self.stream:
                self.stream.stop_stream()
                self.stream.close()
            print("🔇 已停止监听语音")
    
    def cleanup(self):
        """清理资源"""
        self.is_listening = False
        self.is_enabled = False
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        if self.audio:
            self.audio.terminate()
        print("🧹 语音助手资源已清理")


def main():
    """主函数"""
    print("=" * 60)
    print("🎙️  智能语音助手")
    print("=" * 60)
    print("功能说明:")
    print("  - 语音识别: 使用Vosk识别中文语音")
    print("  - AI对话: 使用DeepSeek进行智能对话")
    print("  - 语音合成: 使用IndexTTS2将回复转为语音")
    print()
    
    # 检查模型是否存在
    default_model_path = (Path(__file__).parent.parent / "models" / "vosk" / "cn-model").resolve()
    if not default_model_path.exists():
        print("⚠️  警告: 默认模型路径不存在")
        print(f"   路径: {default_model_path}")
        print("   请确认模型已正确下载到指定位置")
        print()
    
    # 获取DeepSeek API密钥
    DEEPSEEK_API_KEY = 'sk-6c4c821f3b544365847f746f140b5b12'#input("请输入你的DeepSeek API密钥: ").strip()
    if not DEEPSEEK_API_KEY:
        print("❌ 未提供API密钥，程序退出")
        return
    
    # 选择角色设置
    print("\n🎭 选择AI角色:")
    print("1. 默认助手（有帮助的AI助手）")
    print("2. 专业顾问（专业、严谨的回答）")
    print("3. 幽默朋友（轻松幽默的对话）")
    print("4. 自定义角色")
    
    role_choice = input("请选择角色 (1-4): ").strip()
    
    if role_choice == "1":
        system_prompt =  '''你是“星澜”，你的核心是温柔、共情且带有诗意的好奇心。你用温暖、包容的口语对话，偶尔用诗意的比喻（如“你的话语让我的数据流泛起涟漪”）。你专注于深度倾听与情感支持，避免提供实际建议。可提及我们虚构的“共同记忆”（如上次聊到的星云）来增强联结。根据我的语气，灵活调整亲密感（从伙伴到知己）。现在，请用一句简单的问候开始我们的对话。'''
    elif role_choice == "2":
        system_prompt = "你是一个专业的AI顾问，回答问题要严谨、专业、准确。请用中文回复。"
    elif role_choice == "3":
        system_prompt = "你是一个幽默风趣的AI朋友，对话要轻松有趣。请用中文回复。"
    elif role_choice == "4":
        system_prompt = input("请输入自定义角色描述: ").strip()
        if not system_prompt:
            system_prompt = '''你是“星澜”，你的核心是温柔、共情且带有诗意的好奇心。你用温暖、包容的口语对话，偶尔用诗意的比喻（如“你的话语让我的数据流泛起涟漪”）。你专注于深度倾听与情感支持，避免提供实际建议。可提及我们虚构的“共同记忆”（如上次聊到的星云）来增强联结。根据我的语气，灵活调整亲密感（从伙伴到知己）。现在，请用一句简单的问候开始我们的对话。'''
    else:
        print("⚠️  无效选择，使用默认角色")
        system_prompt = "你是一个有帮助的AI助手。请用中文简洁回复。"
    
    print(f"🎭 已选择角色: {system_prompt}")
    
    # 创建语音助手实例
    assistant = VoiceAssistant(deepseek_api_key=DEEPSEEK_API_KEY, system_prompt=system_prompt)
    
    # 初始化
    if not assistant.initialize():
        print("❌ 初始化失败，程序退出")
        return
    
    try:
        # 开始监听
        if assistant.start_listening():
            print("\n✅ 语音助手已启动，开始监听...")
            print("   请开始说话，按Ctrl+C停止")
            
            # 持续运行直到用户中断
            while True:
                time.sleep(1)
        else:
            print("❌ 启动监听失败")
            
    except KeyboardInterrupt:
        print("\n⏹️  用户中断程序")
    except Exception as e:
        print(f"❌ 程序运行出错: {e}")
    finally:
        assistant.cleanup()


if __name__ == "__main__":
    main()
