#!/usr/bin/env python3
"""
自动运行的YOLO检测+MQTT上传系统
启动后自动开始检测和上传，无需手动操作
"""

import cv2
import numpy as np
import onnxruntime as ort
import time
import json
import base64
import hmac
import hashlib
from urllib.parse import quote
import paho.mqtt.client as mqtt
from datetime import datetime

# 模型配置
MODEL_PATH = "youjian2.onnx"
CONFIDENCE_THRESHOLD = 0.3
NMS_THRESHOLD = 0.4
INPUT_SIZE = 640

# 你的自定义类别
CLASS_NAMES = ["black", "bar code", "letter"]

# MQTT配置 - 使用OneNET平台（与image_uploader.py相同）
ServerUrl = "mqtts.heclouds.com"
ServerPort = 1883
DeviceName = "image"
Productid = "BLtcdRR26W"
accesskey = "OFlBdWtic1g2Q0kyZ09rdW5Vcm5qVHUyY1N0UEJGTmc="

# 发布的topic - 检测结果上传
Pub_topic = "$sys/" + Productid + "/" + DeviceName + "/dp/post/json"

# 订阅的topic
Sub_topic1 = "$sys/" + Productid + "/" + DeviceName + "/dp/post/json/accepted"
Sub_topic2 = "$sys/" + Productid + "/" + DeviceName + "/dp/post/json/rejected"

class AutoMQTTUploader:
    def __init__(self):
        """初始化MQTT上传器"""
        self.connected = False
        self.client = None
        self.upload_success = False
        self.upload_error = None

    def get_token(self):
        """生成OneNET认证token（与image_uploader.py相同）"""
        version = '2018-10-31'
        res = "products/" + Productid + "/devices/" + DeviceName
        # 用户自定义token过期时间
        et = str(int(time.time()) + 36000000)
        # 签名方法，支持md5、sha1、sha256
        method = 'sha1'
        # 对access_key进行decode
        key = base64.b64decode(accesskey)

        # 计算sign
        org = et + '\n' + method + '\n' + res + '\n' + version
        sign_b = hmac.new(key=key, msg=org.encode(), digestmod=method)
        sign = base64.b64encode(sign_b.digest()).decode()

        # value 部分进行url编码，method/res/version值较为简单无需编码
        sign = quote(sign, safe='')
        res = quote(res, safe='')

        # token参数拼接
        token = 'version=%s&res=%s&et=%s&method=%s&sign=%s' % (version, res, et, method, sign)
        return token
    
    def on_connect(self, client, userdata, flags, reason_code, properties=None):
        """连接回调（与image_uploader.py相同）"""
        if hasattr(reason_code, 'is_failure'):
            if reason_code.is_failure:
                print(f"❌ MQTT连接失败: {reason_code}")
                self.connected = False
            else:
                print("✅ MQTT连接成功: " + mqtt.connack_string(reason_code))
                self.connected = True
                # 连接成功后订阅topic
                client.subscribe(Sub_topic1)
                client.subscribe(Sub_topic2)
                print(f"已订阅: {Sub_topic1}")
                print(f"已订阅: {Sub_topic2}")
        else:
            # 兼容旧版本
            if reason_code == 0:
                print("✅ MQTT连接成功")
                self.connected = True
                client.subscribe(Sub_topic1)
                client.subscribe(Sub_topic2)
            else:
                print(f"❌ MQTT连接失败: {reason_code}")
                self.connected = False

    def on_message(self, client, userdata, message):
        """消息接收回调"""
        topic = message.topic
        payload = str(message.payload, 'utf-8')

        print(f"收到消息 - Topic: {topic}")
        print(f"消息内容: {payload}")

        if topic == Sub_topic1:
            print("✅ 检测结果上传成功!")
            self.upload_success = True
        elif topic == Sub_topic2:
            print("❌ 检测结果上传失败!")
            self.upload_error = payload

    def on_publish(self, client, userdata, mid, reason_code=None, properties=None):
        """发布回调"""
        print(f"消息发布成功，消息ID: {mid}")
        if reason_code is not None:
            print(f"发布状态: {reason_code}")
    
    def connect(self):
        """连接到OneNET MQTT服务器（与image_uploader.py相同）"""
        try:
            # 获取认证token
            token = self.get_token()
            print("Token生成成功")

            # 创建MQTT客户端
            self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, DeviceName)
            self.client.on_connect = self.on_connect
            self.client.on_message = self.on_message
            self.client.on_publish = self.on_publish

            # 设置用户名和密码（在连接前设置）
            self.client.username_pw_set(Productid, token)

            # 连接到服务器
            print(f"正在连接到 {ServerUrl}:{ServerPort}")
            self.client.connect(ServerUrl, port=ServerPort, keepalive=120)

            # 开始循环
            self.client.loop_start()

            # 等待连接建立
            for i in range(10):  # 等待5秒
                if self.connected:
                    return True
                time.sleep(0.5)

            print("❌ MQTT连接超时")
            return False

        except Exception as e:
            print(f"❌ MQTT连接错误: {e}")
            return False
    
    def upload_detection_result(self, image, boxes, scores, class_ids):
        """上传检测结果到OneNET（使用OneNET数据格式）"""
        if not self.connected or not self.client:
            return False

        try:
            # 重置状态
            self.upload_success = False
            self.upload_error = None

            # 编码图像（高压缩）
            _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 40])
            image_base64 = base64.b64encode(buffer).decode('utf-8')

            # 构建检测结果数据
            detection_data = {
                "timestamp": datetime.now().isoformat(),
                "detection_count": len(boxes),
                "detections": []
            }

            for box, score, class_id in zip(boxes, scores, class_ids):
                x1, y1, x2, y2 = box
                class_name = CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else f"Class_{class_id}"

                detection_data["detections"].append({
                    "class": class_name,
                    "confidence": float(score),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)]
                })

            # 构建OneNET格式的消息
            payload = {
                "id": int(time.time()),  # 使用整数时间戳作为ID
                "dp": {
                    "detection_result": [{
                        "v": json.dumps(detection_data)
                    }],
                    "detection_image": [{
                        "v": image_base64[:500] if len(image_base64) > 500 else image_base64  # 限制图像大小
                    }]
                }
            }

            # 发布消息
            message_json = json.dumps(payload)
            print(f"正在发布检测结果到 topic: {Pub_topic}")
            print(f"载荷大小: {len(message_json)/1024:.1f} KB")

            result = self.client.publish(Pub_topic, message_json, qos=1)

            if result.rc == 0:
                # 等待上传结果确认
                timeout = 10  # 10秒超时
                start_time = time.time()

                while not self.upload_success and not self.upload_error and (time.time() - start_time) < timeout:
                    time.sleep(0.1)

                return self.upload_success
            else:
                print(f"❌ 发布失败: {result.rc}")
                return False

        except Exception as e:
            print(f"❌ 上传错误: {e}")
            return False

class SimpleYOLODetector:
    def __init__(self, model_path):
        """初始化检测器"""
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
    
    def preprocess(self, image):
        """预处理图像"""
        input_image = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE))
        input_image = input_image.astype(np.float32) / 255.0
        input_image = np.transpose(input_image, (2, 0, 1))
        input_image = np.expand_dims(input_image, axis=0)
        return input_image
    
    def postprocess(self, outputs, original_shape):
        """后处理检测结果"""
        predictions = outputs[0]
        predictions = predictions[0].T
        
        boxes = []
        scores = []
        class_ids = []
        
        for prediction in predictions:
            x_center, y_center, width, height = prediction[:4]
            class_scores = prediction[4:6]
            
            if len(class_scores) == 2:
                class_scores = np.append(class_scores, 0.1)
            
            confidence = np.max(class_scores)
            class_id = np.argmax(class_scores)
            
            if confidence > CONFIDENCE_THRESHOLD:
                scale_x = original_shape[1] / INPUT_SIZE
                scale_y = original_shape[0] / INPUT_SIZE
                
                x1 = int((x_center - width / 2) * scale_x)
                y1 = int((y_center - height / 2) * scale_y)
                x2 = int((x_center + width / 2) * scale_x)
                y2 = int((y_center + height / 2) * scale_y)
                
                x1 = max(0, min(x1, original_shape[1]))
                y1 = max(0, min(y1, original_shape[0]))
                x2 = max(0, min(x2, original_shape[1]))
                y2 = max(0, min(y2, original_shape[0]))
                
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    scores.append(float(confidence))
                    class_ids.append(int(class_id))
        
        if len(boxes) > 0:
            indices = cv2.dnn.NMSBoxes(boxes, scores, CONFIDENCE_THRESHOLD, NMS_THRESHOLD)
            if len(indices) > 0:
                indices = indices.flatten()
                return [boxes[i] for i in indices], [scores[i] for i in indices], [class_ids[i] for i in indices]
        
        return [], [], []
    
    def detect(self, image):
        """执行检测"""
        input_data = self.preprocess(image)
        outputs = self.session.run(self.output_names, {self.input_name: input_data})
        boxes, scores, class_ids = self.postprocess(outputs, image.shape)
        return boxes, scores, class_ids

def draw_detections(image, boxes, scores, class_ids):
    """绘制检测结果"""
    for box, score, class_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = box
        
        if class_id < len(CLASS_NAMES):
            class_name = CLASS_NAMES[class_id]
        else:
            class_name = f"Class_{class_id}"
        
        # 绘制边界框
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # 绘制标签
        label = f"{class_name}: {score:.2f}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        
        cv2.rectangle(image, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), (0, 255, 0), -1)
        
        cv2.putText(image, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    
    return image

def main():
    """主函数 - 自动运行系统"""
    print("=" * 60)
    print("🚀 自动YOLO检测+MQTT上传系统")
    print("=" * 60)
    print("启动后自动开始检测和上传，按 'q' 键退出")
    print("=" * 60)
    
    # 初始化检测器
    try:
        print("正在加载YOLO模型...")
        detector = SimpleYOLODetector(MODEL_PATH)
        print("✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return
    
    # 初始化MQTT上传器
    print("正在连接MQTT服务器...")
    uploader = AutoMQTTUploader()
    mqtt_connected = uploader.connect()
    
    # 打开摄像头
    print("正在打开摄像头...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 无法打开摄像头")
        return
    
    print("✅ 系统启动完成！")
    print(f"   检测模式: 实时检测")
    print(f"   上传模式: {'自动上传' if mqtt_connected else '离线模式'}")
    print("-" * 60)
    
    # 运行变量
    frame_count = 0
    detection_count = 0
    upload_count = 0
    last_upload_time = 0
    total_detections = {"black": 0, "bar code": 0, "letter": 0}
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # 实时检测
            try:
                boxes, scores, class_ids = detector.detect(frame)
                
                if len(boxes) > 0:
                    detection_count += 1
                    
                    # 更新统计
                    detected_objects = []
                    for score, class_id in zip(scores, class_ids):
                        if class_id < len(CLASS_NAMES):
                            class_name = CLASS_NAMES[class_id]
                            total_detections[class_name] += 1
                            detected_objects.append(f"{class_name}({score:.2f})")
                    
                    print(f"🔍 检测 #{detection_count}: {', '.join(detected_objects)}")
                    
                    # 自动上传
                    current_time = time.time()
                    if mqtt_connected and (current_time - last_upload_time) > 3:
                        if uploader.upload_detection_result(frame, boxes, scores, class_ids):
                            upload_count += 1
                            last_upload_time = current_time
                            print(f"📤 上传成功 #{upload_count}")
                
                # 绘制检测结果
                frame = draw_detections(frame, boxes, scores, class_ids)
                
            except Exception as e:
                print(f"❌ 检测错误: {e}")
            
            # 显示信息
            cv2.putText(frame, f"Detections: {detection_count}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Uploads: {upload_count}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"MQTT: {'Connected' if mqtt_connected else 'Offline'}", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if mqtt_connected else (0, 0, 255), 2)
            
            # 显示画面
            cv2.imshow("Auto Detection System", frame)
            
            # 只检查退出键
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("🛑 用户退出")
                break
    
    except KeyboardInterrupt:
        print("\n⚠️  程序被中断")
    except Exception as e:
        print(f"❌ 运行错误: {e}")
    
    finally:
        # 清理资源
        cap.release()
        cv2.destroyAllWindows()
        if uploader.client:
            uploader.client.loop_stop()
            uploader.client.disconnect()
        
        # 最终统计
        print("\n📊 运行统计:")
        print(f"   总检测: {detection_count} 次")
        print(f"   总上传: {upload_count} 次")
        for class_name, count in total_detections.items():
            print(f"   {class_name}: {count} 次")
        print("程序已退出")

if __name__ == "__main__":
    main()




import paho.mqtt.client as mqtt
import json
import base64
import hmac
import time
from urllib.parse import quote
import cv2
import io
from PIL import Image
import threading

# ============ MQTT 配置 ============
ServerUrl = "mqtts.heclouds.com"
ServerPort = 1883
DeviceName = "image"
Productid = "BLtcdRR26W"
accesskey = "OFlBdWtic1g2Q0kyZ09rdW5Wcm5qVHUyY1N0UEJGTmc="

Pub_topic = f"$sys/{Productid}/{DeviceName}/dp/post/json"

# 全局变量
latest_frame = None
lock = threading.Lock()

# ============ Token 生成 ============
def get_token():
    version = '2018-10-31'
    res = f"products/{Productid}/devices/{DeviceName}"
    et = str(int(time.time()) + 3600 * 24)
    method = 'sha1'
    key = base64.b64decode(accesskey)
    org = et + '\n' + method + '\n' + res + '\n' + version
    sign_b = hmac.new(key=key, msg=org.encode(), digestmod=method)
    sign = base64.b64encode(sign_b.digest()).decode()
    sign = quote(sign, safe='')
    res = quote(res, safe='')
    return f"version={version}&res={res}&et={et}&method={method}&sign={sign}"

# ============ 压缩帧 ============
def compress_frame_to_base64(frame, max_size_kb=150, target_width=640):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img)

    # 缩放
    scale = target_width / pil_img.width
    new_height = int(pil_img.height * scale)
    pil_img = pil_img.resize((target_width, new_height), Image.Resampling.LANCZOS)

    # 压缩
    buffer = io.BytesIO()
    pil_img.save(buffer, format='JPEG', quality=75)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

# ============ 创建载荷 ============
def create_image_payload(base64_data):
    return json.dumps({
        "id": int(time.time()),
        "dp": {"image": [{"v": base64_data}]}
    })

# ============ MQTT 线程 ============
def mqtt_send_loop(mqttc, send_fps=3):
    global latest_frame
    interval = 1 / send_fps
    while True:
        time.sleep(interval)
        with lock:
            if latest_frame is None:
                continue
            frame_copy = latest_frame.copy()

        # 压缩并发送
        b64_data = compress_frame_to_base64(frame_copy)
        payload = create_image_payload(b64_data)
        mqttc.publish(Pub_topic, payload, qos=0)  # 用 qos=0 降低延迟

# ============ 摄像头采集线程 ============
def camera_loop():
    global latest_frame
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 无法打开摄像头")
        return
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        with lock:
            latest_frame = frame

# ============ 主程序 ============
def main():
    token = get_token()
    mqttc = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, DeviceName)
    mqttc.username_pw_set(Productid, token)
    mqttc.connect(ServerUrl, port=ServerPort, keepalive=60)
    mqttc.loop_start()

    # 启动线程
    threading.Thread(target=camera_loop, daemon=True).start()
    threading.Thread(target=mqtt_send_loop, args=(mqttc, 3), daemon=True).start()

    print("📹 实时传输已启动（按 Ctrl+C 停止）")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("🛑 停止传输")
        mqttc.loop_stop()
        mqttc.disconnect()

if __name__ == "__main__":
    main()
