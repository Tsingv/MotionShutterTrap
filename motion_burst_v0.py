import gphoto2 as gp
import cv2
import numpy as np
import os
import time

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

def trigger_burst(camera, count=3):
    """触发连拍"""
    print(f">>> 触发连拍：开始拍摄 {count} 张照片...")
    for i in range(count):
        try:
            # trigger_capture 是异步触发快门
            camera.trigger_capture()
            print(f"  [拍摄] 第 {i+1} 张指令已发送")
            time.sleep(0.5) 
        except Exception as e:
            print(f"  [错误] 拍摄第 {i+1} 张失败: {e}")
            break
    print(">>> 连拍序列完成，进入冷却期...")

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

    window_name = "Camera Preview - Continuous Trigger Mode"
    cv2.namedWindow(window_name)

    # 1. 获取第一帧用于选择 ROI
    print("等待预览流...")
    frame = None
    while frame is None:
        frame = get_preview_image(camera)
        if frame is not None:
            break
        time.sleep(0.1)

    # 2. 框选多个 ROI
    print("\n--- ROI 选择说明 ---")
    print("1. 用鼠标框选一个区域")
    print("2. 按下 'Enter' 或 'Space' 保存该区域并继续选择下一个")
    print("3. 按下 'ESC' 键完成所有区域选择并开始监控")
    
    rois = cv2.selectROIs(window_name, frame, fromCenter=False, showCrosshair=True)
    
    if len(rois) == 0:
        print("未选择任何 ROI，退出。")
        camera.exit()
        cv2.destroyAllWindows()
        return

    print(f"已选择 {len(rois)} 个监控区域。")
    
    # 3. 初始化监控变量
    # 参考帧：存储“无人/空场”状态的背景
    reference_frames = [None] * len(rois)
    # 无运动计数：用于自动更新背景（适应光照）
    no_motion_counts = [0] * len(rois)
    REF_UPDATE_INTERVAL = 100 # 约 10-20 秒无运动后更新背景
    
    THRESHOLD = 25      # 像素变化阈值
    SENSITIVITY = 0.05  # 5% 的面积变化
    BURST_COUNT = 5     # 连拍张数
    COOLDOWN = 1        # 连拍后的冷却时间（秒）

    print(f"进入持续触发模式... | 连拍: {BURST_COUNT} | 冷却: {COOLDOWN}s")
    
    try:
        while True:
            frame = get_preview_image(camera)
            if frame is None:
                continue

            motion_detected = False
            triggered_roi_index = -1

            # 遍历所有 ROI 进行检测
            for i, (x, y, w, h) in enumerate(rois):
                # 裁剪 ROI 并转为灰度
                roi_img = frame[y:y+h, x:x+w]
                roi_gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
                roi_gray = cv2.GaussianBlur(roi_gray, (21, 21), 0)

                # 初始化背景参考帧
                if reference_frames[i] is None:
                    reference_frames[i] = roi_gray
                    continue

                # 对比【当前帧】与【初始空场背景】
                delta = cv2.absdiff(reference_frames[i], roi_gray)
                thresh = cv2.threshold(delta, THRESHOLD, 255, cv2.THRESH_BINARY)[1]
                change_percent = np.sum(thresh == 255) / (w * h)

                # 绘制状态
                color = (0, 0, 255) if change_percent > SENSITIVITY else (0, 255, 0)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, f"ROI {i}: {change_percent:.1%}", (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                if change_percent > SENSITIVITY:
                    motion_detected = True
                    triggered_roi_index = i
                    no_motion_counts[i] = 0 # 检测到有人，重置计时器
                else:
                    no_motion_counts[i] += 1
                    # 如果持续空场，缓慢更新背景参考帧以适应光影变化
                    if no_motion_counts[i] > REF_UPDATE_INTERVAL:
                        reference_frames[i] = roi_gray
                        no_motion_counts[i] = 0

            cv2.imshow(window_name, frame)

            # 触发连拍
            if motion_detected:
                print(f"检测到 ROI {triggered_roi_index} 状态变更（有人停留）！")
                trigger_burst(camera, count=BURST_COUNT)
                
                # 连拍结束后冷却，但【不清除】参考帧
                # 只要场景没变回原来的“空场”状态，下一轮循环会立即再次触发
                time.sleep(COOLDOWN)
                print("冷却结束，继续检测状态差异...")

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    finally:
        print("退出中...")
        camera.exit()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
