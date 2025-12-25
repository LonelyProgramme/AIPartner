# -*- coding: utf-8 -*-
import requests
import json
import time
import sys
from typing import Optional, Dict, Any

# Python 3默认使用UTF-8编码，无需额外设置


class DeepSeekAPIClient:
    """DeepSeek API客户端"""
    
    # DeepSeek Chat API的端点（请根据官方文档确认最新地址）
    API_URL = "https://api.deepseek.com/chat/completions"
    
    def __init__(self, api_key: str, model: str = "deepseek-chat"):
        """
        初始化DeepSeek API客户端
        
        Args:
            api_key: DeepSeek API密钥
            model: 使用的模型名称，默认为deepseek-chat
        """
        self.api_key = api_key
        self.model = model
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
    
    def chat_completion(self, message: str, system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """
        发送消息到DeepSeek API并获取回复
        
        Args:
            message: 用户消息（语音识别出的文本）
            system_prompt: 可选的系统提示，用于设定AI角色
            
        Returns:
            API响应字典，包含回复内容和元数据
        """
        messages = []
        
        # 添加系统提示（如果有）
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        # 添加用户消息
        messages.append({"role": "user", "content": message})
        
        # 构建请求数据[citation:4][citation:6]
        data = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 2000
        }
        
        try:
            # 发送POST请求[citation:2][citation:4]
            response = requests.post(
                self.API_URL,
                headers=self.headers,
                json=data,  # 使用json参数自动序列化并设置Content-Type[citation:2]
                timeout=30  # 设置超时时间[citation:4]
            )
            
            # 检查响应状态[citation:2][citation:4]
            response.raise_for_status()
            
            # 解析JSON响应[citation:2]
            result = response.json()
            
            # 提取AI回复
            if "choices" in result and len(result["choices"]) > 0:
                ai_reply = result["choices"][0]["message"]["content"]
                result["extracted_reply"] = ai_reply
            
            return result
            
        except requests.exceptions.RequestException as e:
            # 处理网络或HTTP错误[citation:4]
            error_msg = f"API请求失败: {str(e)}"
            if hasattr(e.response, 'status_code'):
                error_msg += f" (状态码: {e.response.status_code})"
            print(f"❌ {error_msg}")
            return {"error": error_msg, "success": False}
        except json.JSONDecodeError as e:
            error_msg = f"响应解析失败: {str(e)}"
            print(f"❌ {error_msg}")
            return {"error": error_msg, "success": False}
        except Exception as e:
            # 安全处理异常信息，避免编码错误
            try:
                error_msg = f"未知错误: {str(e)}"
                print(f"❌ {error_msg}")
                return {"error": error_msg, "success": False}
            except UnicodeEncodeError:
                # 如果str(e)失败，使用repr()或直接返回异常类型
                error_msg = f"未知错误: {type(e).__name__}"
                print(f"❌ {error_msg}")
                return {"error": error_msg, "success": False}
    
    def chat_completion_with_messages(self, messages: list) -> Dict[str, Any]:
        """
        使用消息列表发送到DeepSeek API并获取回复
        
        Args:
            messages: 消息列表，格式为 [{"role": "system/user/assistant", "content": "消息内容"}, ...]
            
        Returns:
            API响应字典，包含回复内容和元数据
        """
        # 构建请求数据
        data = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 2000
        }
        
        try:
            # 发送POST请求
            response = requests.post(
                self.API_URL,
                headers=self.headers,
                json=data,  # 使用json参数自动序列化并设置Content-Type
                timeout=30  # 设置超时时间
            )
            
            # 检查响应状态
            response.raise_for_status()
            
            # 解析JSON响应
            result = response.json()
            
            # 提取AI回复
            if "choices" in result and len(result["choices"]) > 0:
                ai_reply = result["choices"][0]["message"]["content"]
                result["extracted_reply"] = ai_reply
            
            return result
            
        except requests.exceptions.RequestException as e:
            # 处理网络或HTTP错误
            error_msg = f"API请求失败: {str(e)}"
            if hasattr(e.response, 'status_code'):
                error_msg += f" (状态码: {e.response.status_code})"
            print(f"❌ {error_msg}")
            return {"error": error_msg, "success": False}
        except json.JSONDecodeError as e:
            error_msg = f"响应解析失败: {str(e)}"
            print(f"❌ {error_msg}")
            return {"error": error_msg, "success": False}
        except Exception as e:
            # 安全处理异常信息，避免编码错误
            try:
                error_msg = f"未知错误: {str(e)}"
                print(f"❌ {error_msg}")
                return {"error": error_msg, "success": False}
            except UnicodeEncodeError:
                # 如果str(e)失败，使用repr()或直接返回异常类型
                error_msg = f"未知错误: {type(e).__name__}"
                print(f"❌ {error_msg}")
                return {"error": error_msg, "success": False}

    def get_status(self) -> str:
        """获取API客户端状态"""
        return f"DeepSeek API客户端 (模型: {self.model})"