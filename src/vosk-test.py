#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立的Vosk语音识别程序
从ai_companion_tts_fixed.py中提取的SimpleSpeechRecognizer类
提供独立的中文语音识别功能
"""

import os
import json
import time
from pathlib import Path

try:
    import pyaudio
    import vosk
    from vosk import Model, KaldiRecognizer
    from DeepSeekAPIClient import DeepSeekAPIClient
except ImportError as e:
    print(f"❌ 导入依赖失败: {e}")
    print("请安装必要的依赖:")
    print("pip install pyaudio vosk")
    exit(1)


class VoskSpeechRecognizer:
    """独立的Vosk语音识别器"""
    
    def __init__(self, model_path=None, on_text_callback=None):
        """
        初始化语音识别器
        
        Args:
            model_path: Vosk模型路径，如果为None则使用默认路径
            on_text_callback: 识别到文本时的回调函数
        """
        self.on_text_callback = on_text_callback
        self.audio = None
        self.stream = None
        self.model = None
        self.recognizer = None
        self.is_listening = False
        self.is_enabled = True
        
        # 设置默认模型路径
        if model_path is None:
            self.model_path = (Path(__file__).parent.parent / "models" / "vosk" / "cn-model").resolve()
        else:
            self.model_path = Path(model_path).resolve()
    
    def initialize(self):
        """初始化语音识别系统"""
        try:
            print(f"\n🗣️  加载语音模型:")
            print(f"   - 完整路径: {self.model_path}")
            print(f"   - 是否存在: {'是' if self.model_path.exists() else '否'}")
            
            if not self.model_path.exists():
                print("\n❌ 错误: 语音模型路径不存在")
                print("请确认以下目录存在且包含cn-model:")
                print(f"   {self.model_path.parent}")
                print("\n可以手动指定模型路径:")
                print("recognizer = VoskSpeechRecognizer('/path/to/your/vosk-model')")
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
                    print(f"🎤 识别到语音实时: {text}")
                    if self.on_text_callback:
                        self.on_text_callback(text)
        return (in_data, pyaudio.paContinue)
    
    def stop_listening(self):
        """停止监听"""
        if self.is_listening:
            self.is_listening = False
            self.is_enabled = False
            if self.stream:
                self.stream.stop_stream()
                self.stream.close()
            print("🔇 已停止监听语音")
    
    def disable(self):
        """禁用语音识别"""
        if self.is_enabled:
            self.is_enabled = False
            print("🔇 语音识别已禁用")
    
    def enable(self):
        """启用语音识别"""
        if not self.is_enabled:
            self.is_enabled = True
            print("🔊 语音识别已启用")
    
    def get_status(self):
        """获取状态信息"""
        status = "启用" if self.is_enabled else "禁用"
        listening = "监听中" if self.is_listening else "未监听"
        return f"语音识别: {status}, {listening}"
    
    def cleanup(self):
        """清理资源"""
        self.is_listening = False
        self.is_enabled = False
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        if self.audio:
            self.audio.terminate()
        print("🧹 语音识别资源已清理")


def test_recognizer():
    """测试语音识别功能"""
    print("🧪 开始语音识别测试...")
    
    def on_text_detected(text):
        """识别到文本时的回调函数"""
        print(f"📝 回调函数收到文本: {text}")
    
    # 创建识别器
    recognizer = VoskSpeechRecognizer(on_text_callback=on_text_detected)
    
    # 初始化
    if not recognizer.initialize():
        print("❌ 初始化失败，测试终止")
        return False
    
    try:
        # 开始监听
        if recognizer.start_listening():
            print("\n🎯 语音识别测试开始，请说话...")
            print("   测试将在30秒后自动结束")
            
            # 运行30秒
            time.sleep(30)
            
            # 停止监听
            recognizer.stop_listening()
            print("✅ 测试完成")
            return True
        else:
            print("❌ 启动监听失败")
            return False
            
    except KeyboardInterrupt:
        print("\n⏹️  用户中断测试")
        recognizer.stop_listening()
        return True
    except Exception as e:
        print(f"❌ 测试过程中出错: {e}")
        return False
    finally:
        recognizer.cleanup()


def main():
    """主函数 - 独立运行语音识别程序"""
    print("=" * 50)
    print("🎙️  Vosk语音识别程序")
    print("=" * 50)
    print("功能说明:")
    print("  - 使用Vosk中文大模型进行语音识别")
    print("  - 实时监听麦克风输入")
    print("  - 将语音转换为文本输出")
    print("  - 支持自定义回调函数处理识别结果")
    print()
    
    # 检查模型是否存在
    default_model_path = (Path(__file__).parent.parent / "models" / "vosk" / "cn-model").resolve()
    if not default_model_path.exists():
        print("⚠️  警告: 默认模型路径不存在")
        print(f"   路径: {default_model_path}")
        print("   请确认模型已正确下载到指定位置")
        print()
    
    print("选择运行模式:")
    print("1. 测试模式（运行30秒自动停止）")
    print("2. 持续监听模式（手动停止）")
    print("3. 仅检查模型状态")
    
    try:
        choice = input("\n请输入选择 (1-3): ").strip()
        
        if choice == "1":
            # 测试模式
            success = test_recognizer()
            if success:
                print("✅ 测试成功完成")
            else:
                print("❌ 测试失败")
                
        elif choice == "2":
            # 持续监听模式
            print("\n🎙️  进入持续监听模式...")
            print("   请开始说话，按Ctrl+C停止")
            
            # 请替换为你的实际DeepSeek API密钥
            DEEPSEEK_API_KEY = "sk-6c4c821f3b544365847f746f140b5b12"  # ← 这里要换成真实的API密钥
            
            # 创建API客户端实例
            deepseek_client = DeepSeekAPIClient(api_key=DEEPSEEK_API_KEY)
            
            def on_text_detected(text):
                """识别到文本时的回调函数 - 增强版，发送到DeepSeek API"""
                print(f"🎤 识别到语音: {text}")
                print("🔄 正在发送到DeepSeek API...")
                
                # 发送到DeepSeek API
                start_time = time.time()
                response = deepseek_client.chat_completion(
                    message=text,
                    system_prompt="你是一个有帮助的AI助手。请用中文简洁回复。"
                )
                elapsed_time = time.time() - start_time
                
                # 处理API响应
                if "extracted_reply" in response:
                    ai_reply = response["extracted_reply"]
                    print(f"🤖 DeepSeek回复 ({elapsed_time:.2f}s):")
                    print(f"   {ai_reply}")
                    print("-" * 50)
                elif "error" in response:
                    # 安全处理错误信息，避免编码错误
                    try:
                        print(f"❌ API错误: {response['error']}")
                    except UnicodeEncodeError:
                        # 如果包含无法编码的字符，使用安全方式显示
                        print(f"❌ API错误: [包含无法显示的字符]")
                else:
                    print(f"⚠️  未知响应格式: {response}")
            
            # 创建识别器并传入增强的回调函数
            recognizer = VoskSpeechRecognizer(on_text_callback=on_text_detected)
            
            # ====== 新增：初始化和启动监听 ======
            if recognizer.initialize():
                try:
                    recognizer.start_listening()
                    # 持续运行直到用户中断
                    print("\n✅ 语音识别已启动，开始监听...")
                    while True:
                        time.sleep(1)
                except KeyboardInterrupt:
                    print("\n⏹️  用户中断程序")
                finally:
                    recognizer.cleanup()
            else:
                print("❌ 语音识别初始化失败，程序退出")
                
        elif choice == "3":
            # 检查模型状态
            print("\n🔍 检查模型状态...")
            model_path = (Path(__file__).parent.parent / "models" / "vosk" / "cn-model").resolve()
            print(f"模型路径: {model_path}")
            print(f"路径存在: {'是' if model_path.exists() else '否'}")
            
            if model_path.exists():
                print("📁 模型目录内容:")
                for item in model_path.iterdir():
                    print(f"  - {item.name}")
            else:
                print("❌ 模型目录不存在")
                
        else:
            print("❌ 无效选择")
            
    except KeyboardInterrupt:
        print("\n👋 程序已退出")
    except Exception as e:
        print(f"❌ 程序运行出错: {e}")


if __name__ == "__main__":
    main()
