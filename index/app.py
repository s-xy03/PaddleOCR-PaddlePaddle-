from flask import Flask, send_from_directory
import os

app = Flask(__name__, static_folder='static')   # 静态文件目录为 static

# 访问根路径时返回 index.html
@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

# 如果需要支持其他静态资源（目前没有），可以这样配置
# @app.route('/<path:path>')
# def static_files(path):
#     return send_from_directory('static', path)

if __name__ == '__main__':
    # host='0.0.0.0' 使服务监听所有网络接口，允许局域网访问
    # port=5000 可自定义，注意防火墙允许该端口
    app.run(host='0.0.0.0', port=5000, debug=True)