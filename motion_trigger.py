import gphoto2 as gp
import cv2
import numpy as np
import os
import time
import io

def clear_mac_usb_processes():
    """杀掉 macOS 上占用相机的默认进程"""
    print("正在清理 macOS 占用相机的底层进程...")
    os.system("killall -9 ptpcamerad 2>/dev/null") 
    time.sleep(1)

def get_preview_image(camera):
    """从相机获取预览帧并转换为 OpenCV 格式"""
    try:
        camera_file = camera.capture_preview()
        file_data = camera_file.get_data_and_size()
        data = np.frombuffer(file_data, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return image
    except Exception as e:
        print(f"获取预览失败: {e}")
        return None

def main():
    clear_mac_usb_processes()
    
    camera = gp.Camera()
    try:
        print("正在连接相机...")
        camera.init()
        print("连接成功！")
    except gp.GPhoto2Error as e:
        print(f"无法初始化相机: {e}")
        return

    window_name = "Camera Preview - Select ROI (Press Space/Enter to confirm)"
    cv2.namedWindow(window_name)

    # 1. 获取第一帧用于选择 ROI
    print("等待预览流...")
    frame = None
    while frame is None:
        frame = get_preview_image(camera)
        if frame is not None:
            break
        time.sleep(0.1)

    # 2. 框选 ROI
    # selectROI 会阻塞，直到按下 Enter 或 Space
    roi = cv2.selectROI(window_name, frame, fromCenter=False, showCrosshair=True)
    x, y, w, h = [int(v) for v in roi]
    
    if w <= 0 or h <= 0:
        print("未选择有效的 ROI，退出。")
        camera.exit()
        cv2.destroyAllWindows()
        return

    print(f"已选择 ROI: x={x}, y={y}, w={w}, h={h}")
    
    # 3. 动态检测循环
    prev_roi_gray = None
    # 灵敏度设置
    THRESHOLD = 25  # 像素值变化阈值
    SENSITIVITY = 0.05  # 变化面积比例阈值 (5%)

    print("进入监控模式... (按 'q' 退出)")
    
    try:
        while True:
            frame = get_preview_image(camera)
            if frame is None:
                continue

            # 裁剪 ROI 并转为灰度图
            current_roi = frame[y:y+h, x:x+w]
            current_roi_gray = cv2.cvtColor(current_roi, cv2.COLOR_BGR2GRAY)
            current_roi_gray = cv2.GaussianBlur(current_roi_gray, (21, 21), 0)

            if prev_roi_gray is not None:
                # 计算差异
                frame_delta = cv2.absdiff(prev_roi_gray, current_roi_gray)
                thresh = cv2.threshold(frame_delta, THRESHOLD, 255, cv2.THRESH_BINARY)[1]
                
                # 计算变化比例
                change_percent = np.sum(thresh == 255) / (w * h)
                
                # 在画面上显示变化百分比
                cv2.putText(frame, f"Change: {change_percent:.2%}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # 画出 ROI 框
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

                if change_percent > SENSITIVITY:
                    print(f"检测到运动! 变化比例: {change_percent:.2%}。 正在拍照...")
                    # 停止预览流显示，执行拍照
                    try:
                        camera.trigger_capture()
                        print("拍照命令已发送")
                        # 拍照后可能需要等待相机恢复，有些相机在拍照时会中断预览
                        time.sleep(2) 
                    except Exception as e:
                        print(f"拍照失败: {e}")
                    
                    # 拍照后重置参考帧，避免连续触发
                    prev_roi_gray = None
                    continue

            prev_roi_gray = current_roi_gray

            cv2.imshow(window_name, frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    finally:
        print("退出中...")
        camera.exit()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
