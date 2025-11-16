import numpy as np
import paho.mqtt.client as mqtt
import time
import pickle
import json
# -------------------------- 配置参数 --------------------------
BROKER_HOST = "127.0.0.1"  # MQTT 服务器地址（如：test.mosquitto.org）
BROKER_PORT = 1883  # MQTT 服务器端口（默认 1883，SSL 用 8883）
KEEPALIVE = 60  # 心跳间隔（秒）
TOPIC = "egdw/machinelab/data"  # 订阅的主题（用户指定的主题）
PULBISH_TOPIC = "egdw/machinelab/action"
CLIENT_ID = "python_subscriber_" + str(int(time.time()))  # 客户端唯一ID（避免重复）
QOS = 0  # 服务质量（0:最多一次，1:至少一次，2:恰好一次）

model = pickle.load(open("model.pkl", "rb"))


# -------------------------- 回调函数 --------------------------
def on_connect(client, userdata, flags, rc):
    """连接成功回调函数"""
    if rc == 0:
        print(f"✅ 连接 MQTT 服务器成功（{BROKER_HOST}:{BROKER_PORT}）")
        # 连接成功后订阅主题
        client.subscribe(TOPIC, qos=QOS)
        print(f"🔔 已订阅主题：{TOPIC}（QoS={QOS}）")
    else:
        print(f"❌ 连接失败，错误代码：{rc}")


def on_message(client, userdata, msg):
    """接收消息回调函数"""
    try:
        payload = msg.payload.decode("utf-8")  # 解码消息内容（默认二进制）
        data = json.loads(payload)
        if data["type"] == "final_score":
            print(f"分数：{data['score']}")
        elif data["type"] == "state":
            car = data['car']
            obstacles = data['obstacles']
            obs_temp_list = []
            for i, obstacle in enumerate(obstacles):
                if i >= 4:
                    continue
                obs_temp_list.append(
                    [car['x'], obstacle['x'], obstacle['y'], obstacle['w'], obstacle['h'], obstacle['x'], obstacle['y'],
                     obstacle['speed']])
            if len(obs_temp_list) < 4:
                # 对于数量不满足的填一个固定值
                while len(obs_temp_list) < 4:
                    obs_temp_list.append([-300, -300, -300, -300, -300, -300, -300, 0])
            obs_temp_list = np.array(obs_temp_list).reshape(-1, 32)
            # 预测
            # 0 无操作 1 左移 2 右移
            prediction = model.predict(obs_temp_list)
            result = prediction[0]
            print(f"🔮 模型预测：{result}")
            if result == 0:
                client.publish(PULBISH_TOPIC, "none")
            elif result == 1:
                client.publish(PULBISH_TOPIC, "left")
            elif result == 2:
                client.publish(PULBISH_TOPIC, "right")
    except Exception as e:
        print(f"❌ 消息处理失败：{e}")


def on_disconnect(client, userdata, rc):
    """断开连接回调函数"""
    if rc != 0:
        print(f"⚠️ 意外断开连接，错误代码：{rc}")
    print("🔌 已断开与 MQTT 服务器的连接")


# -------------------------- 主函数 --------------------------
def main():
    # 创建 MQTT 客户端实例
    client = mqtt.Client(client_id=CLIENT_ID, clean_session=True)
    # 设置回调函数
    client.on_connect = on_connect
    client.on_message = on_message
    client.on_disconnect = on_disconnect
    # 连接 MQTT 服务器
    try:
        client.connect(BROKER_HOST, BROKER_PORT, keepalive=KEEPALIVE)
    except Exception as e:
        print(f"❌ 连接服务器失败：{e}")
        return

    # 循环监听消息（阻塞式，会持续处理回调）
    client.loop_forever()


if __name__ == "__main__":
    print("🚀 MQTT 订阅客户端启动...")
    main()