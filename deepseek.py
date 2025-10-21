from flask import Flask, request, jsonify
import requests

deepseek_app = Flask(__name__)
DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"
API_KEY = "sk-596bf5c9c022406292f2f5f7f16e4587"  # 替换为你的API密钥

@deepseek_app.route('/')
def index():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>DeepSeek Chat</title>
        <style>
            body { max-width: 600px; margin: 0 auto; padding: 20px; }
            #chatbox { height: 400px; border: 1px solid #ccc; padding: 10px; overflow-y: auto; margin-bottom: 10px; }
            .message { margin: 5px 0; padding: 8px; border-radius: 5px; }
            .user { background: #e3f2fd; margin-left: 20px; }
            .bot { background: #f5f5f5; margin-right: 20px; }
            input { width: 80%; padding: 10px; }
            button { width: 18%; padding: 10px; }
        </style>
    </head>
    <body>
        <div id="chatbox"></div>
        <div>
            <input type="text" id="input" placeholder="输入消息...">
            <button onclick="sendMessage()">发送</button>
        </div>
        <script>
            function addMessage(role, content) {
                const chatbox = document.getElementById('chatbox');
                const div = document.createElement('div');
                div.className = `message ${role}`;
                div.innerHTML = content;
                chatbox.appendChild(div);
                chatbox.scrollTop = chatbox.scrollHeight;
            }

            async function sendMessage() {
                const input = document.getElementById('input');
                const message = input.value;
                if (!message) return;
                
                addMessage('user', message);
                input.value = '';
                
                try {
                    const response = await fetch('/chat', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ messages: [{ role: 'user', content: message }] })
                    });
                    
                    const data = await response.json();
                    addMessage('bot', data.choices[0].message.content);
                } catch (error) {
                    addMessage('bot', '出错啦: ' + error.message);
                }
            }
        </script>
    </body>
    </html>
    '''

@deepseek_app.route('/chat', methods=['POST'])
def chat():
    data = {
        "model": "deepseek-chat",
        "messages": request.json['messages']
    }
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    response = requests.post(DEEPSEEK_URL, json=data, headers=headers)
    return jsonify(response.json())

if __name__ == '__main__':
    deepseek_app.run()