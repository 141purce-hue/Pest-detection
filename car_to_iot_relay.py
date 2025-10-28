#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
车载到物联网AI视频中继器 - CPU优化版
接收车载视频流(9999端口) → YOLOv8目标检测(CPU) → 发送到物联网终端(10.46.28.192:8888)
专为CPU环境优化，提供稳定的图像识别性能，修改为显示所有识别结果
"""
import cv2
import numpy as np
import socket
import struct
import threading
import time
import onnxruntime as ort
import queue

class CarToIoTRelay:
    def __init__(self, show_display=True, enable_ai=True, show_info=True, save_images=False, save_folder="captured_frames", model_output="auto", use_camera=False, camera_index=0):
        """
        车载到物联网AI视频中继器
        """
        # 网络配置
        self.receive_port = 9999           # 接收车载视频端口 (车载发送到9999)
        self.iot_ip = "192.168.0.102"      # 物联网终端IP
        self.iot_port = 9999              # 物联网终端端口
        self.model_path = "best.onnx"     # YOLO模型路径        

        # 功能配置
        self.show_display = show_display   # 是否显示传输画面
        self.enable_ai = enable_ai         # 是否启用AI模型
        self.show_info = show_info         # 是否显示统计信息
        self.current_display_frame = None  # 当前显示的帧
        self.display_lock = threading.Lock()  # 显示帧的线程锁

        # 图片保存配置
        self.save_images = save_images     # 是否保存图片
        self.save_folder = save_folder     # 保存文件夹
        self.frame_counter = 0             # 帧计数器
        # 输入源选择：False=UDP视频（默认），True=本地摄像头
        self.use_camera = use_camera
        self.camera_index = camera_index
        # 模型输出格式切换：'auto' | 'yolov8' | 'custom'
        # auto 自动识别，yolov8 为(1,84,8400)，custom 为(1,8,N)
        self.model_output = model_output

        # 创建socket
        self.receive_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.receive_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # SO_REUSEPORT 仅在Linux上可用，Windows不支持
        try:
            self.receive_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        except AttributeError:
            pass  # Windows系统忽略此选项
        self.receive_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2*1024*1024)

        self.send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.send_sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 2*1024*1024)

        # 处理队列
        self.process_queue = queue.Queue(maxsize=2)

        # 加载AI模型（如果启用）
        if self.enable_ai:
            self.load_model()
        else:
            print("🚫 AI模型已禁用，仅显示画面")
            # 设置默认值避免属性错误
            self.input_shape = [1, 3, 384, 384]  # 默认形状
            self.ort_session = None

        # 统计
        self.stats = {
            'received': 0,
            'processed': 0,
            'sent': 0,
            'detections': 0,
            'inference_time': 0,
            'total_inference_time': 0,
            'start_time': time.time(),
            'fps': 0,
            'latency': 0
        }

        # 移除稳定性投票相关变量
        self.last_sent_frame_id = -1
        self.last_processed_frame_id = -1  # 避免重复处理同一帧

        # 显示标注
        self.display_label = "Waiting..."  # 当前显示的标签
        self._last_annotated_frame = None  # 保存最后一个带检测框的图像

        self.running = False
        
        print(f"🤖 车载到物联网{'AI' if self.enable_ai else ''}中继器初始化完成")
        print(f"📥 接收: 车载视频端口 {self.receive_port} (车载→电脑)")
        print(f"📤 发送: 物联网 {self.iot_ip}:{self.iot_port} (电脑→物联网)")
        print(f"🧠 AI模式: {'启用' if self.enable_ai else '禁用'} (显示所有识别结果)")
        print(f"🎥 输入源: {'本地摄像头' if self.use_camera else 'UDP视频流'}")

    def load_model(self):
        """
        加载YOLOv8 ONNX模型 - CPU优化版 
        """
        try:
            print(f"🧠 加载YOLOv8模型: {self.model_path}")
            print(f"🔍 ONNX Runtime 版本: {ort.__version__}")
            print("🖥️ 使用CPU模式进行推理")

            # 创建会话选项 - CPU优化   前面的时间有点久，后面要加快   现在卡住了，。。。。。
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            # CPU模式优化：使用更多线程
            import os
            cpu_count = os.cpu_count()
            sess_options.intra_op_num_threads = min(cpu_count, 12)
            sess_options.inter_op_num_threads = min(cpu_count // 2, 6)
            sess_options.execution_mode = ort.ExecutionMode.ORT_PARALLEL

            # 启用内存模式优化
            sess_options.enable_mem_pattern = True
            sess_options.enable_cpu_mem_arena = True

            print(f"🔧 CPU优化配置:")
            print(f"   推理线程: {sess_options.intra_op_num_threads}")
            print(f"   并行线程: {sess_options.inter_op_num_threads}")
            print(f"   CPU核心数: {cpu_count}")

            # 只使用CPU提供者
            providers = ['CPUExecutionProvider']

            self.ort_session = ort.InferenceSession(
                self.model_path,
                providers=providers,
                sess_options=sess_options
            )

            # 获取模型信息
            self.input_name = self.ort_session.get_inputs()[0].name
            self.input_shape = self.ort_session.get_inputs()[0].shape

            print(f"✅ YOLOv8模型加载成功")
            print(f"   输入形状: {self.input_shape}")
            print(f"   使用提供者: CPUExecutionProvider")
            print(f"💻 CPU模式已优化，准备就绪")

            # 草莓病害类别（仅3类）
            # 与模型训练类别严格一致，便于切换模型
            self.class_names = ['strawberry_powdery', 'strawberry_anthra', 'strawberry_nofruit']
            self.class_names_cn = ['白粉病', '炭疽病', '无果实']
            self.colors = [(0, 0, 255), (255, 0, 0), (255, 255, 0)]

        except Exception as e:
            print(f"❌ 加载模型失败: {e}")
            raise

    def preprocess_image(self, image):
        try:
            # 如果AI禁用，直接返回None
            if not self.enable_ai:  
                return None, None, None, None

            # 获取输入尺寸
            input_h, input_w = self.input_shape[2], self.input_shape[3]

            # CPU模式下先缩小图像，减少计算量 

            h, w = image.shape[:2] 
            if w >460 or h > 680: 
                scale_down = min(460/w,680/h)
                new_w = int(w * scale_down)
                new_h = int(h * scale_down)
                image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            # 调整图像大小并保持宽高比  
            h, w = image.shape[:2]
            scale = min(input_w / w, input_h / h)
            new_w, new_h = int(w * scale), int(h * scale)

            # 缩放图像 - CPU模式使用快速插值
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            # 创建填充图像
            padded = np.full((input_h, input_w, 3), 114 , dtype=np.uint8)
            pad_x = (input_w - new_w) // 2
            pad_y = (input_h - new_h) // 2
            padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

            # 转换为模型输入格式
            input_tensor = padded.astype(np.float32) / 255.0
            input_tensor = np.transpose(input_tensor, (2, 0, 1))
            input_tensor = np.expand_dims(input_tensor, axis=0)

            return input_tensor, scale, pad_x, pad_y

        except Exception as e:
            print(f"❌ 预处理失败: {e}")
            return None, None, None, None

    def run_inference(self, input_tensor):
        """
        运行YOLOv8推理
        """
        try:
            # 如果AI禁用，直接返回None
            if not self.enable_ai or self.ort_session is None:
                return None

            outputs = self.ort_session.run(None, {self.input_name: input_tensor})
            return outputs[0]
        except Exception as e:
            print(f"❌ 推理失败: {e}")
            return None

    def postprocess_detections(self, outputs, original_image, scale, pad_x, pad_y, conf_threshold=0.5, iou_threshold=0.45):
        """
        统一YOLO后处理（兼容两种输出格式）：
        - 格式A（常见YOLOv8导出）：(1, 84, 8400) → 每列: [x, y, w, h, obj, cls0..]
        - 格式B（自定义简化）：(1, 8, N) → 每列: [x, y, w, h, cls0, cls1, cls2, cls3]

        采用“邮件测试”代码思路：
        1) 提取候选框与分类分数
        2) 依据置信度阈值过滤
        3) 执行NMS（OpenCV DNN的NMSBoxes）
        4) 绘制并返回所有检测框及标签

        """
        try:
            if outputs is None:
                return original_image, []

            boxes = []   # [x1, y1, w, h]
            scores = []  # 置信度
            class_ids = []

            out = outputs
            # 自动判断输出维度
            if len(out.shape) == 3:
                # 形如 (1, C, N) 或 (1, N, C)
                if out.shape[1] < out.shape[2]:
                    # (1, C, N) → 转为 (N, C)
                    out = np.transpose(out, (0, 2, 1))
                out = out[0]  # (N, C)
            elif len(out.shape) == 2:
                # (N, C)
                out = out
            else:
                # 其它形状尝试对齐为 (N, C)
                out = out.reshape(out.shape[-1], -1)

            N, C = out.shape

            # 判断是否为YOLOv8标准(84)或自定义(>=7)
            # 标准YOLOv8: C >= 5 + num_classes，且包含obj分数
            # 自定义: C == 4 + num_classes
            if C >= 5 + len(self.class_names):
                # 标准YOLOv8风格（含obj）
                for i in range(N):
                    x, y, w, h = out[i, 0], out[i, 1], out[i, 2], out[i, 3]
                    obj = out[i, 4]
                    cls_scores = out[i, 5:5+len(self.class_names)]
                    cls_id = int(np.argmax(cls_scores))
                    score = float(obj * cls_scores[cls_id])
                    if score >= conf_threshold:
                        # 映射回原图坐标（center形式 → x1y1wh，再到原图）
                        x_center = (x - pad_x) / scale
                        y_center = (y - pad_y) / scale
                        w_img = w / scale
                        h_img = h / scale
                        x1 = int(x_center - w_img / 2)
                        y1 = int(y_center - h_img / 2)
                        x1 = max(0, min(x1, original_image.shape[1]))
                        y1 = max(0, min(y1, original_image.shape[0]))
                        w_box = int(min(w_img, original_image.shape[1] - x1))
                        h_box = int(min(h_img, original_image.shape[0] - y1))
                        boxes.append([x1, y1, w_box, h_box])
                        scores.append(score)
                        class_ids.append(cls_id)
            else:
                # 自定义输出（无obj，仅cls分数; 这里按3类处理）
                for i in range(N):
                    if C < 7:
                        continue
                    x, y, w, h = out[i, 0], out[i, 1], out[i, 2], out[i, 3]
                    cls_scores = out[i, 4:4+len(self.class_names)]
                    cls_id = int(np.argmax(cls_scores))
                    score = float(cls_scores[cls_id])
                    if score >= conf_threshold:
                        x_center = (x - pad_x) / scale
                        y_center = (y - pad_y) / scale
                        w_img = w / scale
                        h_img = h / scale
                        x1 = int(x_center - w_img / 2)
                        y1 = int(y_center - h_img / 2)
                        x1 = max(0, min(x1, original_image.shape[1]))
                        y1 = max(0, min(y1, original_image.shape[0]))
                        w_box = int(min(w_img, original_image.shape[1] - x1))
                        h_box = int(min(h_img, original_image.shape[0] - y1))
                        boxes.append([x1, y1, w_box, h_box])
                        scores.append(score)
                        class_ids.append(cls_id)

            # NMS
            indices = []
            if boxes:
                try:
                    indices = cv2.dnn.NMSBoxes(boxes, scores, conf_threshold, iou_threshold)
                except Exception:
                    # OpenCV有时返回不同结构，做兼容
                    indices = list(range(len(boxes)))

            detections = []
            if len(indices) > 0:
                # indices 可能是list或ndarray([[i], ...])
                flat_indices = [int(i) if isinstance(i, (int, np.integer)) else int(i[0]) for i in indices]
                for idx in flat_indices:
                    x1, y1, w_box, h_box = boxes[idx]
                    x2 = x1 + w_box
                    y2 = y1 + h_box
                    cls_id = class_ids[idx]
                    detections.append({
                        'bbox': (x1, y1, x2, y2),
                        'confidence': float(scores[idx]),
                        'class_id': int(cls_id),
                        'class_name': self.class_names[cls_id] if cls_id < len(self.class_names) else f'Class_{cls_id}'
                    })

            if detections:
                annotated_image = self.draw_detections(original_image, detections)
                detection_labels = [d['class_name'] for d in detections]
                return annotated_image, detection_labels
            else:
                return original_image, []

        except Exception as e:
            print(f"❌ 后处理失败: {e}")
            return original_image, []

    def draw_detections(self, image, detections):
        """
        在图像上绘制所有检测结果
        """
        try:
            result_image = image.copy()

            for detection in detections:
                x1, y1, x2, y2 = detection['bbox']
                confidence = detection['confidence']
                class_name = detection['class_name']
                class_id = detection['class_id']

                # 选择颜色
                color = self.colors[class_id % len(self.colors)]

                # 绘制边界框
                cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 2)

                # 绘制标签（包含置信度）
                #label = f"{class_name}: {confidence:.2f}"
                label = f"{class_name}"

                # 使用清晰的字体大小
                font_scale = 0.6
                thickness = 2
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]

                # 标签背景
                cv2.rectangle(result_image, (x1, y1 - label_size[1] - 10),
                            (x1 + label_size[0] + 8, y1), color, -1)

                # 标签文字
                cv2.putText(result_image, label, (x1 + 4, y1 - 6),
                          cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)

            return result_image

        except Exception as e:
            print(f"❌ 绘制检测结果失败: {e}")
            return image

    def receive_thread(self):
        """
        接收车载视频线程 - 4字节格式版本
        """
        print("📥 启动车载视频接收线程（4字节格式）...")

        # 摄像头输入模式
        if self.use_camera:
            print(f"🎥 使用摄像头作为输入源: index={self.camera_index}")
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            last_log_time = time.time()
            frame_id = 0
            while self.running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue
                frame_id += 1
                self.stats['received'] += 1

                current_time = time.time()
                if current_time - last_log_time >= 5.0:
                    print(f"📥 摄像头接收状态: 最新帧 {frame_id}, 大小: {frame.shape}")
                    last_log_time = current_time

                try:
                    self.process_queue.put_nowait((frame_id, frame))
                except queue.Full:
                    try:
                        _, _ = self.process_queue.get_nowait()
                        self.process_queue.put_nowait((frame_id, frame))
                    except queue.Empty:
                        pass

            if 'cap' in locals():
                cap.release()
            return

        # 尝试绑定端口，如果失败则重试
        bind_success = False
        for attempt in range(3):
            try:
                self.receive_sock.bind(('0.0.0.0', self.receive_port))
                print(f"✅ 绑定接收端口 {self.receive_port} 成功 (尝试 {attempt + 1})")
                bind_success = True
                break
            except Exception as e:
                print(f"⚠️ 绑定端口失败 (尝试 {attempt + 1}): {e}")
                if attempt < 2:
                    print(f"🔄 等待2秒后重试...")
                    time.sleep(2)
                else:
                    print(f"❌ 绑定端口最终失败，请检查端口是否被占用")
                    return

        if not bind_success:
            return

        last_log_time = time.time()
        packet_count = 0

        while self.running:
            try:
                data, addr = self.receive_sock.recvfrom(65536)
                packet_count += 1

                # 每5秒显示一次接收日志
                current_time = time.time()
                if current_time - last_log_time >= 5.0:
                    print(f"📥 接收状态: 已收到 {packet_count} 个数据包，来源: {addr[0]}:{addr[1]}")
                    last_log_time = current_time
                    packet_count = 0
                
                if len(data) < 4:
                    print(f"⚠️ 数据包太短: {len(data)} bytes")
                    continue

                try:
                    frame_id = struct.unpack('!I', data[:4])[0]  
                    jpeg_data = data[4:]  

                    # 直接解码图像
                    nparr = np.frombuffer(jpeg_data, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                    if frame is not None:
                        self.stats['received'] += 1
                        # 每30帧显示一次成功日志
                        if frame_id % 30 == 0:
                            print(f"✅ 帧 {frame_id} 解码成功: {frame.shape}, 大小: {len(jpeg_data)} bytes")

                        # 直接添加到处理队列
                        try:
                            self.process_queue.put_nowait((frame_id, frame))
                        except queue.Full:
                            # 队列满，丢弃旧帧
                            try:
                                _, _ = self.process_queue.get_nowait()
                                self.process_queue.put_nowait((frame_id, frame))
                            except queue.Empty:
                                pass
                    else:
                        if frame_id % 30 == 0:  # 减少错误日志
                            print(f"❌ 帧 {frame_id} 解码失败")

                except struct.error as e:
                    if packet_count % 100 == 0:  # 减少错误日志
                        print(f"❌ 数据包解析错误: {e}")
                except Exception as e:
                    if packet_count % 100 == 0:  # 减少错误日志
                        print(f"❌ 图像解码错误: {e}")

            except Exception as e:
                if self.running:
                    print(f"❌ 接收错误: {e}")

    def process_thread(self):
        """
        处理线程 - 显示所有识别结果
        """
        if self.enable_ai:
            print("🧠 启动AI处理线程（显示所有结果）...")
        else:
            print("📺 启动画面处理线程（无AI）...")

        # 处理帧计数
        processed_count = 0

        while self.running:
            try:
                frame_id, frame = self.process_queue.get(timeout=1)

                # 避免重复处理同一帧
                if frame_id <= self.last_processed_frame_id:
                    continue

                self.last_processed_frame_id = frame_id
                processed_count += 1

                if self.enable_ai:
                    # 每30帧显示一次详细信息
                    if frame_id % 30 == 0:
                        print(f"🧠 处理帧 {frame_id}, 图像尺寸: {frame.shape}")

                    # AI预处理
                    input_tensor, scale, pad_x, pad_y = self.preprocess_image(frame)
                    if input_tensor is None:
                        # 预处理失败，发送原始帧
                        self.send_to_iot_with_labels(frame, frame_id, ["Preprocess_Error"])
                        continue

                    # 运行推理 - 添加性能监控
                    start_time = time.time()
                    outputs = self.run_inference(input_tensor)
                    inference_time = time.time() - start_time

                    self.stats['total_inference_time'] += inference_time
                    self.stats['inference_time'] = inference_time

                    if outputs is None:
                        # 推理失败，发送原始帧
                        self.send_to_iot_with_labels(frame, frame_id, ["Inference_Error"])
                        continue

                    # 后处理 - 返回所有检测标签
                    annotated_frame, detection_labels = self.postprocess_detections(
                        outputs, frame, scale, pad_x, pad_y)

                    # 保存带检测框的图像用于显示
                    self._last_annotated_frame = annotated_frame

                    self.stats['processed'] += 1
                    self.stats['detections'] += len(detection_labels)  # 统计所有检测数量

                    # 显示所有检测结果
                    if detection_labels:
                        print(f"✅ 帧 {frame_id} 处理完成, 检测结果: {detection_labels} (推理: {inference_time*1000:.1f}ms)")
                    else:
                        if frame_id % 50 == 0:
                            print(f"✅ 帧 {frame_id} 处理完成, 无检测结果 (推理: {inference_time*1000:.1f}ms)")

                    # 发送所有检测结果
                    self.send_to_iot_with_labels(annotated_frame, frame_id, detection_labels)
                else:
                    # 无AI模式：直接发送原始帧
                    self.stats['processed'] += 1

                    if frame_id % 30 == 0:
                        print(f"📺 处理帧 {frame_id}, 图像尺寸: {frame.shape} (无AI模式)")

                    # 直接发送原始帧，无标签
                    self.send_to_iot_with_labels(frame, frame_id, ["No_AI"])

                    # 更新显示
                    if self.show_display:
                        display_frame = self.add_label_to_frame(frame, ["No_AI_Mode"])
                        with self.display_lock:
                            self.current_display_frame = display_frame.copy()

            except queue.Empty:
                continue
            except Exception as e:
                print(f"❌ 处理错误: {e}")

    def send_to_iot_with_labels(self, frame, frame_id, detection_labels):
        """
        发送到物联网终端 - 发送所有检测标签
        """
        try:
            # 避免重复发送同一帧
            if frame_id <= self.last_sent_frame_id and "No_AI" not in detection_labels:
                return

            # 分离显示和发送逻辑
            # 1. 发送到物联网：发送带标注的帧（如有最新检测框），否则发送原始帧
            send_frame = frame.copy()
            if hasattr(self, '_last_annotated_frame') and self._last_annotated_frame is not None:
                send_frame = self._last_annotated_frame.copy()

            # 2. 本地显示：添加所有标注信息
            if self.show_display:
                # 如果是AI模式且有检测结果，使用带检测框的图像
                if self.enable_ai and "No_AI" not in detection_labels and "No_AI_Mode" not in detection_labels:
                    # 使用已经包含检测框的annotated_frame
                    if hasattr(self, '_last_annotated_frame') and self._last_annotated_frame is not None:
                        display_frame = self.add_label_to_frame(frame, detection_labels, self._last_annotated_frame)
                    else:
                        display_frame = self.add_label_to_frame(frame, detection_labels)
                else:
                    # 无AI模式或无检测结果，只添加标注
                    display_frame = self.add_label_to_frame(frame, detection_labels)

                with self.display_lock:
                    self.current_display_frame = display_frame.copy()

            # 编码参数：适中质量，确保在65KB以内
            encode_param = [cv2.IMWRITE_JPEG_QUALITY, 75]
            size_limit = 65000  # 65KB限制（UDP最大包大小）

            # 发送帧到物联网（已可能包含检测框）
            result, encoded_img = cv2.imencode('.jpg', send_frame, encode_param)

            if not result:
                return

            frame_data = encoded_img.tobytes()
            data_size = len(frame_data)

            # 如果太大，降低质量直到符合大小限制
            quality = 75
            while data_size > size_limit and quality > 30:
                quality -= 10
                encode_param = [cv2.IMWRITE_JPEG_QUALITY, quality]
                result, encoded_img = cv2.imencode('.jpg', send_frame, encode_param)
                if result:
                    frame_data = encoded_img.tobytes()
                    data_size = len(frame_data)
                else:
                    return

            if data_size > size_limit:
                # 仍然太大，跳过这一帧
                if frame_id % 30 == 0:
                    print(f"⚠️ 帧 {frame_id} 太大({data_size} bytes)，跳过")
                return

            # 4字节格式：frame_id + jpeg_data
            packet = struct.pack('!I', frame_id) + frame_data
            self.send_sock.sendto(packet, (self.iot_ip, self.iot_port))

            self.stats['sent'] += 1

            # 发送有效标签（3类）
            valid_labels = ['strawberry_powdery', 'strawberry_anthra', 'strawberry_nofruit']
            valid_detections = [lbl for lbl in detection_labels if lbl in valid_labels]
            
            if valid_detections:
                # 发送所有有效标签
                self.send_labels_to_iot(valid_detections)
                print(f"📤 帧 {frame_id} 已发送到物联网 {self.iot_ip}:{self.iot_port} "
                      f"({data_size} bytes, 标签: {valid_detections}, 质量: {quality})")
            else:
                # 无效标签不发送，只显示图像发送
                if frame_id % 50 == 0:  # 每50帧显示一次
                    print(f"📤 帧 {frame_id} 已发送图像到物联网 {self.iot_ip}:{self.iot_port} "
                          f"({data_size} bytes, 质量: {quality})")

            # 更新最后发送的帧ID
            self.last_sent_frame_id = frame_id

        except Exception as e:
            if frame_id % 30 == 0:
                print(f"❌ 发送帧 {frame_id} 失败: {e}")

    def send_labels_to_iot(self, detection_labels):
        """
        发送所有标签到物联网终端
        """
        try:
            # 标签映射
            label_mapping = {
                'strawberry_powdery': 'strawberry_powdery',
                'strawberry_anthra': 'strawberry_anthra',
                'strawberry_nofruit': 'strawberry_nofruit'
            }

            # 转换并发送所有有效标签
            for label in detection_labels:
                if label in label_mapping:
                    mapped_label = label_mapping[label]
                    self.send_sock.sendto(mapped_label.encode('utf-8'), (self.iot_ip, self.iot_port))
                    print(f"📡 发送标签: {mapped_label} → {self.iot_ip}:{self.iot_port}")

        except Exception as e:
            print(f"❌ 发送标签失败: {e}")

    def add_label_to_frame(self, frame, detection_labels=None, detection_result=None):
        """
        在图像上添加所有检测标签信息
        """
        try:
            result_frame = frame.copy()

            # 无AI模式下不显示任何检测标注
            if not self.enable_ai:
                return result_frame

            # 如果提供了检测结果（已包含检测框），直接使用
            if detection_result is not None:
                result_frame = detection_result.copy()
                if not detection_labels:
                    detection_labels = ["Unknown"]
            else:
                # 如果没有提供检测结果，进行实时检测
                input_tensor, scale, pad_x, pad_y = self.preprocess_image(frame)
                if input_tensor is not None:
                    outputs = self.run_inference(input_tensor)
                    if outputs is not None:
                        result_frame, detection_labels = self.postprocess_detections(
                            outputs, frame, scale, pad_x, pad_y, conf_threshold=0.5
                        )
                    else:
                        detection_labels = ["No_Detection"]
                        result_frame = frame.copy()
                else:
                    detection_labels = ["No_Detection"]
                    result_frame = frame.copy()

            # 更新显示标签
            if detection_labels:
                self.display_label = ", ".join(detection_labels)
            else:
                self.display_label = "No_Detection"

            # 左下角显示唯一病虫害种类数量（同类多框计为1）
            valid_labels = {'strawberry_powdery', 'strawberry_anthra', 'strawberry_nofruit'}
            unique_detected = set([lbl for lbl in (detection_labels or []) if lbl in valid_labels])
            count_text = f"sick strawberry {len(unique_detected)}/3"
            cv2.putText(result_frame, count_text,
                       (10, result_frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            return result_frame

        except Exception as e:
            print(f"❌ 添加标签失败: {e}")
            return frame

    def send_to_iot(self, frame, frame_id):
        """
        发送到物联网终端 - 兼容旧版本
        """
        self.send_to_iot_with_labels(frame, frame_id, ["No_Label"])

    def add_window_info(self, frame):
        """在显示窗口添加额外信息"""
        if not self.show_info:
            return frame
            
        info_frame = frame.copy()
        height, width = info_frame.shape[:2]
        
        # 计算FPS
        elapsed = time.time() - self.stats['start_time']
        if elapsed > 0:
            self.stats['fps'] = self.stats['processed'] / elapsed
        
        # 显示统计信息
        stats_text = [
            f"Received: {self.stats['received']}",
            f"Processed: {self.stats['processed']}",
            f"Sent: {self.stats['sent']}",
            f"Detections: {self.stats['detections']}",
            f"FPS: {self.stats['fps']:.1f}",
            f"Inference: {self.stats['inference_time']*1000:.1f}ms"
        ]
        
        # 绘制统计信息
        for i, text in enumerate(stats_text):
            cv2.putText(info_frame, text, (10, height - 40 - i*25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # 显示连接信息
        conn_text = f"Send to: {self.iot_ip}:{self.iot_port}"
        cv2.putText(info_frame, conn_text, (width - 300, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                   
        return info_frame

    def display_thread(self):
        """
        显示线程 - 显示所有识别结果
        """
        if not self.show_display:
            return

        print("📺 启动显示线程...")
        window_name = "Car to IoT Relay - All Detections"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1400, 760)

        # 创建一个默认的等待画面
        waiting_frame = np.zeros((760, 1400, 3), dtype=np.uint8)
        cv2.putText(waiting_frame, "Waiting for video stream...",
                   (420, 320), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        cv2.putText(waiting_frame, "Car to IoT AI Relay (Show All Detections)",
                   (380, 370), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        cv2.putText(waiting_frame, "Press 'q' to quit, 'i' to toggle info",
                   (480, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 255, 128), 2)
        cv2.putText(waiting_frame, "Press 'h' for help",
                   (580, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 128, 128), 2)

        last_display_time = time.time()
        display_fps = 30  # 限制显示帧率为30FPS
        frame_interval = 1.0 / display_fps

        try:
            while self.running:
                current_time = time.time()

                # 控制显示帧率，减少卡顿
                if current_time - last_display_time >= frame_interval:
                    # 获取当前显示帧
                    display_frame = None
                    with self.display_lock:
                        if self.current_display_frame is not None:
                            display_frame = self.current_display_frame.copy()

                    # 显示帧或等待画面
                    if display_frame is not None:
                        # 调整图像大小并添加信息
                        resized_frame = cv2.resize(display_frame, (1400, 760))
                        info_frame = self.add_window_info(resized_frame)
                        cv2.imshow(window_name, info_frame)

                        # 每10帧保存一张图片
                        if self.save_images:
                            self.frame_counter += 1
                            if self.frame_counter % 10 == 0:
                                import os
                                os.makedirs(self.save_folder, exist_ok=True)
                                timestamp = time.strftime("%Y%m%d_%H%M%S")
                                filename = f"frame_{self.frame_counter:06d}_{timestamp}.jpg"
                                filepath = os.path.join(self.save_folder, filename)
                                cv2.imwrite(filepath, resized_frame)
                    else:
                        cv2.imshow(window_name, waiting_frame)

                    last_display_time = current_time

                # 检查按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' 或 ESC
                    self.stop()
                elif key == ord('i'):  # 切换信息显示
                    self.show_info = not self.show_info
                    print(f"ℹ️ 信息显示: {'启用' if self.show_info else '禁用'}")
                elif key == ord('h'):  # 显示帮助
                    print("\n=== 帮助 ===")
                    print("q 或 ESC: 退出程序")
                    print("i: 切换统计信息显示")
                    print("h: 显示帮助信息")
                    print("============\n")

        except Exception as e:
            print(f"❌ 显示线程错误: {e}")
        finally:
            cv2.destroyAllWindows()

    def start(self):
        """启动所有线程"""
        self.running = True
        
        # 启动接收线程
        self.receive_thread_obj = threading.Thread(target=self.receive_thread, daemon=True)
        self.receive_thread_obj.start()
        
        # 启动处理线程
        self.process_thread_obj = threading.Thread(target=self.process_thread, daemon=True)
        self.process_thread_obj.start()
        
        # 启动显示线程
        self.display_thread_obj = threading.Thread(target=self.display_thread, daemon=True)
        self.display_thread_obj.start()

    def stop(self):
        """停止所有线程"""
        print("\n🛑 正在停止中继器...")
        self.running = False
        
        # 等待线程结束
        if hasattr(self, 'receive_thread_obj'):
            self.receive_thread_obj.join(timeout=2)
        if hasattr(self, 'process_thread_obj'):
            self.process_thread_obj.join(timeout=2)
        
        # 关闭socket
        try:
            self.receive_sock.close()
            self.send_sock.close()
        except Exception as e:
            print(f"⚠️ 关闭socket错误: {e}")
        
        # 销毁窗口
        cv2.destroyAllWindows()
        print("✅ 中继器已停止")

if __name__ == "__main__":
    try:
        # 创建并启动中继器
        # 交互式选择：是否启用AI、是否显示窗口、是否显示统计、是否使用摄像头
        ai_in = input("是否启用AI模型识别? (y/n, 默认 y): ").strip().lower()
        display_in = input("是否显示窗口? (y/n, 默认 y): ").strip().lower()
        info_in = input("是否显示统计信息(FPS/TX/RX等)? (y/n, 默认 y): ").strip().lower()
        cam_in = input("是否使用摄像头作为输入? (y/n, 默认 n): ").strip().lower()
        cam_idx = 0
        if cam_in == 'y':
            idx_in = input("摄像头索引: ").strip()
            if idx_in.isdigit():
                cam_idx = int(idx_in)

        """
        ai_in = input()
        display_in = input()
        info_in = input()
        cam_in = input()
        cam_idx = 0
        if cam_in == 'y':
            idx_in = input()
            if idx_in.isdigit:
                cam_idx = int(idx_in)
        """

        # 如果显示画面，询问是否保存图片
        save_images = False
        save_folder = "captured_frames"
        if display_in != 'n':
            save_in = input("是否保存每10帧的画面? (y/n, 默认 y): ").strip().lower()
            save_images = save_in != 'n'  # 默认保存（除非输入n）
            if save_images:
                import os
                if not os.path.exists(save_folder):
                    os.makedirs(save_folder)
                print(f"📸 图片保存已启用，将保存到 {save_folder} 文件夹")

        relay = CarToIoTRelay(
            show_display=(display_in != 'n'),
            enable_ai=(ai_in != 'n'),
            show_info=(info_in != 'n'),
            save_images=save_images,
            save_folder=save_folder,
            use_camera=(cam_in == 'y'),
            camera_index=cam_idx
        )

        """
        relay = CarToIoTRelay(
            show_display=(display_in != 'n'),
            enable_ai=(ai_in != 'n'),
            show_info=(info_in != 'n'),
            save_images=save_images,
            save_folder=save_folder,
            use_camera=(cam_in == 'y'),
            camera_index=cam_idx
        )
        """

        relay.start()
        
        # 保持主线程运行
        while relay.running:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n⚠️ 接收到中断信号")
    finally:
        if 'relay' in locals():
            relay.stop()
