import win32file        # 导入库文件，实现python和cpp程序跨进程通信
import struct           # 二进制打包/解包工具，把字符串这些转为二进制
import cv2              # Opencv库
import json             # 序列化工具
import socket           # 网络通信库
from ultralytics import YOLO            # Ultralytics 官方 YOLO 库

# 1. 通信配置
# 电脑 IP
QUEST_PYTHON_IP = "192.168.100.147"
QUEST_PYTHON_PORT = 50001

# 初始化 UDP 客户端（只管发，不建立连接）
udp_client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


# 2. 从 C++ 读取距离数据的辅助函数
def read_distance(pipe):            # pipe是已经打开命名管道的句柄
    try:
        # 从管道读取长度4字节的二进制数据
        _, raw_len = win32file.ReadFile(pipe, 4)
        # 读取状态、读到的二进制字节，_代表丢弃无用的状态值。
        msg_len = struct.unpack("I", raw_len)[0]        # "I" = unsigned int

        # 读取JSON数据
        _, data = win32file.ReadFile(pipe, msg_len)
        # 根据上面解析出的长度，再从管道读取对应字节的真实 JSON 二进制数据。
        result = json.loads(data.decode())          # data.decode()：二进制字节转 utf-8 字符串 json.loads()：字符串转回 Python 字典
        return result
    except:
        return None             #捕获管道异常返回None，防止程序崩溃



# 3. 初始化 YOLO 和 命名管道
model = YOLO("yolov8n.pt")

pipe = win32file.CreateFile(
    r'\\.\pipe\yolo_pipe',     # 管道固定路径，C++ 程序必须创建同名管道才能对接
    win32file.GENERIC_WRITE | win32file.GENERIC_READ,     # 同时拥有管道读写权限，发图像给Cpp和读雷达数据
    0,              # 无共享模式，管道只能当前程序占用
    None,           # 安全属性默认
    win32file.OPEN_EXISTING,            # 只打开已存在的管道，所以cpp先运行
    0,                                  # 无特殊文件标志
    None                                # 模块句柄为空
)

cap = cv2.VideoCapture(1)               # 打开摄像头设备
# 设置摄像头分辨率
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

print("雷达端 Python YOLO 已启动...")



# 4. 主循环
while True:
    # 持续读取摄像头帧，检测，通信，直到程序关闭
    ret, frame = cap.read()
    if not ret:
        continue

    # 执行推理
    # frame：输入当前摄像头画面
    # device=0：使用 0 号 GPU 加速推理（无 GPU 会自动切 CPU）
    # classes=[2,5,7]：只检测三类目标
    # verbose=False：关闭控制台冗余推理日志，保持界面干净
    # results：推理结果对象，包含所有检测框、类别、置信度
    results = model(frame, device=0, classes=[2, 5, 7], verbose=False)

    # 空列表，存放所有车辆检测框数据，后续序列化发给cpp
    boxes_to_send = []

    # 记录要发给 Quest 的车辆中心点（默认-1表示没识别到）
    target_cx = -1
    target_cy = -1

    # 判断当前帧是否检测到车辆
    if len(results[0].boxes) > 0:
        # boxes 提取所有框坐标 xyxy 格式：[xmin, ymin, xmax, ymax]
        # .cpu()把数据拷贝回cpu内存；.numpy() torch 张量转 Python numpy 数组，方便循环读取数值
        boxes = results[0].boxes.xyxy.cpu().numpy()

        # 提取每个框的类别，2/5/7对应小车，公交，卡车
        classes = results[0].boxes.cls.cpu().numpy()

        # 提取置信度0-1
        confs = results[0].boxes.conf.cpu().numpy()



        #遍历本帧的每个车辆检测框，i是当前框索引
        for i in range(len(boxes)):
            #解包当前框左上角，右下角像素坐标
            xmin, ymin, xmax, ymax = boxes[i]

            # 取出当前框类别，置信度，转为int/float类型
            cls = int(classes[i])
            conf = float(confs[i])

            # 把当前框完整信息存入列表，统一打包发给 C++：坐标 + 类别 + 置信度
            boxes_to_send.append([
                int(xmin), int(ymin), int(xmax), int(ymax), cls, conf
            ])

            # 提取第一辆车的中心点
            if i == 0:
                target_cx = int((xmin + xmax) / 2)
                target_cy = int((ymin + ymax) / 2)

    # --- 1. 发送图像和框给 C++ ---
    _, img_encoded = cv2.imencode(".jpg", frame)
    img_bytes = img_encoded.tobytes()
    bbox_json = json.dumps(boxes_to_send).encode()


    # 组装管道传输完整数据包，自定义协议格式：
    # 4 字节：jpg 图像字节长度（struct 打包无符号 int）
    # 图像二进制完整数据
    # 4 字节：检测框 JSON 字节长度
    # 检测框 JSON 二进制数据
    # C++ 端会按这个顺序解析，先读长度再读对应数据，避免粘包
    packet = (
            struct.pack("I", len(img_bytes)) +
            img_bytes +
            struct.pack("I", len(bbox_json)) +
            bbox_json
    )



    try:
        win32file.WriteFile(pipe, packet)
    except Exception as e:
        print("管道写入失败，C++端可能已断开:", e)
        break



    # 读取 C++ 算好的雷达距离 ，调用上方自定义函数
    cxx_dist_data = read_distance(pipe)

    # 通过 UDP 把车辆中心点像素坐标发给 Quest 电脑
    if target_cx != -1:
        #构建包，存储目标车辆画面中心点xy像素坐标
        udp_msg = {
            "cx": target_cx,
            "cy": target_cy
        }
        try:
            udp_client.sendto(json.dumps(udp_msg).encode('utf-8'), (QUEST_PYTHON_IP, QUEST_PYTHON_PORT))
        except Exception as e:
            pass  # UDP 发送失败直接忽略，不阻塞主线程