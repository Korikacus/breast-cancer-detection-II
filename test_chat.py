#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
聊天功能測試腳本
"""

import requests
import json

def test_chat():
    """測試聊天功能"""
    url = "http://localhost:5000/chat"
    
    # 測試數據
    test_data = {
        "messages": [
            {"role": "user", "content": "你好"}
        ]
    }
    
    try:
        print("正在測試聊天功能...")
        response = requests.post(url, json=test_data, headers={'Content-Type': 'application/json'})
        
        print(f"狀態碼: {response.status_code}")
        print(f"回應內容: {response.text}")
        
        if response.status_code == 200:
            data = response.json()
            if 'choices' in data and data['choices']:
                print("✅ 聊天功能正常")
                return True
            else:
                print("❌ 回應格式不正確")
                return False
        else:
            print(f"❌ 請求失敗: {response.status_code}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("❌ 無法連接到服務器，請確保應用正在運行")
        return False
    except Exception as e:
        print(f"❌ 測試失敗: {str(e)}")
        return False

if __name__ == "__main__":
    test_chat() 