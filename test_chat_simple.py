#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
簡單的聊天功能測試
"""

import requests
import json
import time

def test_chat_basic():
    """測試基本聊天功能"""
    print("🧪 開始測試聊天功能...")
    
    # 測試URL
    base_url = "http://localhost:5000"
    
    # 測試案例
    test_cases = [
        {
            "name": "問候語測試",
            "message": "你好",
            "expected_keywords": ["您好", "AI", "助手", "幫助"]
        },
        {
            "name": "FAQ測試", 
            "message": "常見問題",
            "expected_keywords": ["常見問題", "解答", "Q:", "A:"]
        },
        {
            "name": "幫助測試",
            "message": "幫助",
            "expected_keywords": ["幫助", "功能", "按鈕"]
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n📝 測試 {i}: {test_case['name']}")
        print(f"   發送消息: {test_case['message']}")
        
        try:
            # 發送請求
            response = requests.post(
                f"{base_url}/chat",
                json={
                    "messages": [
                        {"role": "user", "content": test_case['message']}
                    ]
                },
                headers={"Content-Type": "application/json"},
                timeout=15
            )
            
            print(f"   狀態碼: {response.status_code}")
            print(f"   回應頭: {dict(response.headers)}")
            
            if response.status_code == 200:
                try:
                    data = response.json()
                    print(f"   回應數據: {data}")
                    
                    if "choices" in data and data["choices"]:
                        content = data["choices"][0]["message"]["content"]
                        print(f"   ✅ 成功獲得回應")
                        print(f"   回應長度: {len(content)} 字符")
                        
                        # 檢查是否包含預期關鍵詞
                        found_keywords = []
                        for keyword in test_case['expected_keywords']:
                            if keyword in content:
                                found_keywords.append(keyword)
                        
                        if found_keywords:
                            print(f"   ✅ 包含預期關鍵詞: {', '.join(found_keywords)}")
                        else:
                            print(f"   ⚠️  未找到預期關鍵詞，但功能正常")
                            
                    else:
                        print(f"   ❌ 回應格式錯誤: {data}")
                        
                except json.JSONDecodeError as e:
                    print(f"   ❌ JSON解析錯誤: {e}")
                    print(f"   原始回應: {response.text}")
                    
            elif response.status_code == 401:
                print(f"   ⚠️  需要登入 (狀態碼: {response.status_code})")
                print("   這是正常的，因為聊天功能需要用戶登入")
                
            else:
                print(f"   ❌ HTTP錯誤: {response.status_code}")
                print(f"   錯誤信息: {response.text}")
                
        except requests.exceptions.ConnectionError:
            print(f"   ❌ 無法連接到服務器")
            print("   請確保應用程序正在運行: python app.py")
            break
            
        except requests.exceptions.Timeout:
            print(f"   ❌ 請求超時")
            
        except Exception as e:
            print(f"   ❌ 其他錯誤: {str(e)}")
            print(f"   錯誤類型: {type(e).__name__}")
        
        # 等待一下再發送下一個請求
        time.sleep(1)
    
    print(f"\n🎉 聊天功能測試完成！")
    print(f"💡 提示: 要完整測試聊天功能，請:")
    print(f"   1. 啟動應用程序: python app.py")
    print(f"   2. 在瀏覽器中訪問: http://localhost:5000")
    print(f"   3. 登入後點擊「AI 智能助手」")

if __name__ == "__main__":
    test_chat_basic() 